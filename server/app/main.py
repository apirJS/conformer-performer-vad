"""
FastAPI entrypoint for VAD server.
Provides REST and WebSocket endpoints for voice activity detection.
"""

import uuid
import asyncio
import logging
import shutil
import json
import csv
import time
import zipfile
from pathlib import Path
from typing import List, Optional, Dict, Any
from io import BytesIO, StringIO
from contextlib import asynccontextmanager

import torch
import torchaudio
from fastapi import FastAPI, UploadFile, File, Query, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.model import (
    load_model,
    get_model,
    get_device,
    is_model_loaded,
    load_model_by_name,
    get_current_model_name,
    get_current_model_params,
)
from app.processor import get_processor, VADProcessor, StreamProcessor
from app.schemas import (
    DetectionResponse,
    FileResult,
    SpeechSegment,
    HealthResponse,
    SmoothingConfig,
    StreamConfigMessage,
    StreamResultMessage,
    DeviceSwitchRequest,
    ModelSwitchRequest,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Storage for task results
_task_results: Dict[str, DetectionResponse] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler - loads model on startup."""
    logger.info("Starting VAD server...")
    
    # Create temp directory
    temp_dir = Path(settings.VAD_TEMP_DIR)
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    try:
        load_model()
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise
    
    yield
    
    # Cleanup on shutdown
    logger.info("Shutting down VAD server...")
    if temp_dir.exists():
        shutil.rmtree(temp_dir, ignore_errors=True)


# Create FastAPI app
app = FastAPI(
    title="VAD Server",
    description="Voice Activity Detection API using Conformer-Performer model",
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_loaded=is_model_loaded(),
        device=str(get_device()) if is_model_loaded() else "not loaded",
        model_name=get_current_model_name(),
        model_params=get_current_model_params(),
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint (alias)."""
    return await health_check()


@app.post("/switch-device", response_model=HealthResponse)
async def switch_device(request: DeviceSwitchRequest):
    """Switch the computation device (CPU/CUDA)."""
    target_device = request.device.lower()
    
    if target_device not in ["cpu", "cuda"]:
        raise HTTPException(status_code=400, detail="Device must be 'cpu' or 'cuda'")
        
    if target_device == "cuda" and not torch.cuda.is_available():
        raise HTTPException(status_code=400, detail="CUDA is not available on this system")
    
    try:
        # Reload current model on new device
        current_model = get_current_model_name()
        if current_model != "unknown":
            load_model_by_name(current_model, device=torch.device(target_device))
        else:
            load_model(device=torch.device(target_device))
        
        return HealthResponse(
            status="healthy",
            model_loaded=is_model_loaded(),
            device=str(get_device()),
            model_name=get_current_model_name(),
            model_params=get_current_model_params(),
        )
    except Exception as e:
        logger.error(f"Failed to switch device to {target_device}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to switch device: {str(e)}")


@app.post("/switch-model", response_model=HealthResponse)
async def switch_model(request: ModelSwitchRequest):
    """Switch the VAD model (small/full)."""
    target_model = request.model.lower()
    
    if target_model not in ["small", "full"]:
        raise HTTPException(status_code=400, detail="Model must be 'small' or 'full'")
    
    try:
        load_model_by_name(target_model)
        
        return HealthResponse(
            status="healthy",
            model_loaded=is_model_loaded(),
            device=str(get_device()),
            model_name=get_current_model_name(),
            model_params=get_current_model_params(),
        )
    except FileNotFoundError as e:
        logger.error(f"Model file not found: {e}")
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to switch model to {target_model}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to switch model: {str(e)}")


@app.post("/detect", response_model=DetectionResponse)
async def detect_speech(
    files: List[UploadFile] = File(..., description="Audio files to process"),
    threshold: Optional[float] = Query(
        default=None,
        ge=0.0,
        le=1.0,
        description="Confidence threshold (overrides default)"
    ),
    min_speech_duration_ms: Optional[int] = Query(
        default=None,
        ge=0,
        description="Minimum speech duration in ms (overrides default)"
    ),
    min_silence_duration_ms: Optional[int] = Query(
        default=None,
        ge=0,
        description="Minimum silence duration in ms (overrides default)"
    ),
    speech_pad_ms: Optional[int] = Query(
        default=None,
        ge=0,
        description="Speech padding in ms (overrides default)"
    ),
    save_chunks: bool = Query(
        default=True,
        description="Whether to save audio chunks to temp folder"
    ),
):
    """
    Detect speech segments in uploaded audio files.
    
    Returns detected speech segments with timestamps for each file.
    Optional parameters override global defaults for this request.
    """
    task_id = str(uuid.uuid4())
    
    # Build effective config
    effective_config = {
        "threshold": threshold if threshold is not None else settings.VAD_THRESHOLD,
        "min_speech_duration_ms": min_speech_duration_ms if min_speech_duration_ms is not None else settings.VAD_MIN_SPEECH_DURATION_MS,
        "min_silence_duration_ms": min_silence_duration_ms if min_silence_duration_ms is not None else settings.VAD_MIN_SILENCE_DURATION_MS,
        "speech_pad_ms": speech_pad_ms if speech_pad_ms is not None else settings.VAD_SPEECH_PAD_MS,
    }
    
    processor = get_processor()
    results = []
    
    # Create task-specific temp directory
    task_temp_dir = Path(settings.VAD_TEMP_DIR) / task_id
    if save_chunks:
        task_temp_dir.mkdir(parents=True, exist_ok=True)
    
    # Track GPU memory if using CUDA
    gpu_memory_mb = None
    device = get_device()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    
    for file in files:
        try:
            # Read file content
            content = await file.read()
            audio_buffer = BytesIO(content)
            audio_buffer.seek(0)
            
            # Track inference time
            start_time = time.perf_counter()
            
            # Process audio
            segments, duration, speech_ratio = processor.process_audio(
                audio_buffer,
                threshold=threshold,
                min_speech_duration_ms=min_speech_duration_ms,
                min_silence_duration_ms=min_silence_duration_ms,
                speech_pad_ms=speech_pad_ms,
            )
            
            inference_time_ms = (time.perf_counter() - start_time) * 1000
            
            # Save chunks if requested
            chunk_paths = None
            if save_chunks and segments:
                chunk_paths = await _save_audio_chunks(
                    content, 
                    segments, 
                    task_temp_dir, 
                    file.filename
                )
            
            results.append(FileResult(
                filename=file.filename,
                duration=round(duration, 3),
                segments=segments,
                speech_ratio=round(speech_ratio, 4),
                inference_time_ms=round(inference_time_ms, 2),
                chunk_paths=chunk_paths,
            ))
            
        except Exception as e:
            logger.error(f"Error processing {file.filename}: {e}")
            results.append(FileResult(
                filename=file.filename,
                duration=0.0,
                segments=[],
                speech_ratio=0.0,
                inference_time_ms=0.0,
            ))
    
    # Get GPU memory usage if using CUDA
    if device.type == 'cuda':
        gpu_memory_mb = round(torch.cuda.max_memory_allocated() / 1024 / 1024, 2)
    
    response = DetectionResponse(
        task_id=task_id,
        config=effective_config,
        results=results,
        gpu_memory_mb=gpu_memory_mb,
    )
    
    # Store result for later download
    _task_results[task_id] = response
    
    return response


async def _save_audio_chunks(
    audio_content: bytes,
    segments: List[SpeechSegment],
    output_dir: Path,
    original_filename: str,
) -> List[str]:
    """Save audio chunks for detected speech segments."""
    chunk_paths = []
    
    try:
        # Load original audio - try torchaudio first, fallback to pydub
        audio_buffer = BytesIO(audio_content)
        waveform = None
        sr = settings.VAD_SAMPLE_RATE
        
        try:
            audio_buffer.seek(0)
            waveform, sr = torchaudio.load(audio_buffer)
        except Exception as e:
            logger.warning(f"torchaudio failed for chunk saving: {e}, using pydub")
            # Fallback to pydub
            from pydub import AudioSegment
            import numpy as np
            
            audio_buffer.seek(0)
            # Detect format from header
            header = audio_buffer.read(4)
            audio_buffer.seek(0)
            
            try:
                if header.startswith(b'OggS'):
                    audio = AudioSegment.from_ogg(audio_buffer)
                elif header.startswith(b'fLaC'):
                    audio = AudioSegment.from_file(audio_buffer, format='flac')
                elif header.startswith(b'ID3') or header[:2] == b'\xff\xfb':
                    audio = AudioSegment.from_mp3(audio_buffer)
                elif header.startswith(b'RIFF'):
                    audio = AudioSegment.from_wav(audio_buffer)
                else:
                    audio = AudioSegment.from_file(audio_buffer)
                
                # Resample to target sample rate
                if audio.frame_rate != settings.VAD_SAMPLE_RATE:
                    audio = audio.set_frame_rate(settings.VAD_SAMPLE_RATE)
                
                # Convert to mono
                if audio.channels > 1:
                    audio = audio.set_channels(1)
                
                sr = audio.frame_rate
                
                # Convert to float tensor
                samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
                if audio.sample_width == 2:
                    samples = samples / 32768.0
                elif audio.sample_width == 4:
                    samples = samples / 2147483648.0
                
                waveform = torch.from_numpy(samples).unsqueeze(0)
            except Exception as pydub_error:
                logger.error(f"pydub fallback also failed: {pydub_error}")
                return chunk_paths
        
        if waveform is None:
            return chunk_paths
        
        # Resample if necessary
        if sr != settings.VAD_SAMPLE_RATE:
            waveform = torchaudio.functional.resample(waveform, sr, settings.VAD_SAMPLE_RATE)
            sr = settings.VAD_SAMPLE_RATE
        
        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        base_name = Path(original_filename).stem
        
        # Save chunks using scipy (more reliable than torchaudio)
        import scipy.io.wavfile as wavfile
        import numpy as np
        
        for i, segment in enumerate(segments):
            start_sample = int(segment.start * sr)
            end_sample = int(segment.end * sr)
            
            chunk = waveform[:, start_sample:end_sample]
            
            if chunk.shape[1] > 0:
                chunk_filename = f"{base_name}_chunk_{i:04d}_{segment.start:.3f}_{segment.end:.3f}.wav"
                chunk_path = output_dir / chunk_filename
                
                # Convert to int16 for WAV
                chunk_numpy = (chunk.squeeze(0).numpy() * 32767).astype(np.int16)
                wavfile.write(str(chunk_path), sr, chunk_numpy)
                chunk_paths.append(str(chunk_path))
        
    except Exception as e:
        logger.error(f"Error saving chunks: {e}")
    
    return chunk_paths


@app.websocket("/stream")
async def websocket_stream(websocket: WebSocket):
    """
    WebSocket endpoint for real-time streaming VAD.
    
    Accepts JSON text frames to configure (e.g., {"action": "config", "threshold": 0.8})
    and binary audio frames for processing.
    """
    await websocket.accept()
    logger.info("WebSocket connection established")
    
    stream_processor = StreamProcessor()
    
    try:
        while True:
            # Receive message (can be text config or binary audio)
            message = await websocket.receive()
            
            # Check for disconnect
            if message.get("type") == "websocket.disconnect":
                logger.info("WebSocket client disconnected")
                break
            
            if "text" in message:
                # Handle configuration message
                try:
                    data = json.loads(message["text"])
                    action = data.get("action", "")
                    
                    if action == "config":
                        # Update configuration
                        stream_processor.update_config(
                            threshold=data.get("threshold"),
                            min_speech_duration_ms=data.get("min_speech_duration_ms"),
                            min_silence_duration_ms=data.get("min_silence_duration_ms"),
                            speech_pad_ms=data.get("speech_pad_ms"),
                        )
                        await websocket.send_json({
                            "type": "status",
                            "timestamp": time.time(),
                            "message": "Configuration updated",
                        })
                    
                    elif action == "reset":
                        stream_processor.reset()
                        await websocket.send_json({
                            "type": "status",
                            "timestamp": time.time(),
                            "message": "Buffer reset",
                        })
                    
                    elif action == "ping":
                        await websocket.send_json({
                            "type": "status",
                            "timestamp": time.time(),
                            "message": "pong",
                        })
                    
                except json.JSONDecodeError:
                    await websocket.send_json({
                        "type": "error",
                        "timestamp": time.time(),
                        "message": "Invalid JSON",
                    })
            
            elif "bytes" in message:
                # Handle binary audio data
                audio_bytes = message["bytes"]
                
                # Convert bytes to float32 tensor (assuming 16-bit PCM)
                import numpy as np
                audio_array = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                audio_tensor = torch.from_numpy(audio_array)
                
                # Process audio in thread pool to avoid blocking event loop
                result = await asyncio.to_thread(stream_processor.add_audio, audio_tensor)
                
                await websocket.send_json({
                    "type": "result",
                    "timestamp": time.time(),
                    "is_speech": result["is_speech"],
                    "probability": round(result["probability"], 4),
                })
    
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        # Don't try to close - connection may already be closed


@app.get("/download/csv/{task_id}")
async def download_csv(task_id: str):
    """Download detection results as CSV."""
    if task_id not in _task_results:
        raise HTTPException(status_code=404, detail="Task not found")
    
    result = _task_results[task_id]
    
    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(["filename", "segment_index", "start", "end", "duration", "probability"])
    
    for file_result in result.results:
        for i, segment in enumerate(file_result.segments):
            writer.writerow([
                file_result.filename,
                i,
                segment.start,
                segment.end,
                round(segment.end - segment.start, 3),
                segment.probability if segment.probability is not None else "",
            ])
    
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=vad_results_{task_id}.csv"}
    )


@app.get("/download/json/{task_id}")
async def download_json(task_id: str):
    """Download detection results as JSON."""
    if task_id not in _task_results:
        raise HTTPException(status_code=404, detail="Task not found")
    
    result = _task_results[task_id]
    return JSONResponse(content=result.model_dump())


@app.get("/download/zip/{task_id}")
async def download_zip(task_id: str):
    """Download all audio chunks as ZIP file."""
    if task_id not in _task_results:
        raise HTTPException(status_code=404, detail="Task not found")
    
    result = _task_results[task_id]
    task_temp_dir = Path(settings.VAD_TEMP_DIR) / task_id
    
    if not task_temp_dir.exists():
        raise HTTPException(status_code=404, detail="Audio chunks not found")
    
    # Create ZIP in memory
    zip_buffer = BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_result in result.results:
            if file_result.chunk_paths:
                for chunk_path in file_result.chunk_paths:
                    chunk_file = Path(chunk_path)
                    if chunk_file.exists():
                        zf.write(chunk_file, chunk_file.name)
    
    zip_buffer.seek(0)
    return StreamingResponse(
        iter([zip_buffer.getvalue()]),
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename=vad_chunks_{task_id}.zip"}
    )


@app.get("/download/merged/{task_id}")
async def download_merged_wav(task_id: str, file_index: int = 0):
    """Download merged speech audio (all speech segments concatenated)."""
    if task_id not in _task_results:
        raise HTTPException(status_code=404, detail="Task not found")
    
    result = _task_results[task_id]
    
    if file_index >= len(result.results):
        raise HTTPException(status_code=404, detail="File index out of range")
    
    file_result = result.results[file_index]
    
    if not file_result.chunk_paths:
        raise HTTPException(status_code=404, detail="No audio chunks available")
    
    # Load and concatenate chunks using scipy
    import scipy.io.wavfile as wavfile
    import numpy as np
    
    chunks = []
    sr = settings.VAD_SAMPLE_RATE
    
    for chunk_path in file_result.chunk_paths:
        chunk_file = Path(chunk_path)
        if chunk_file.exists():
            try:
                chunk_sr, chunk_data = wavfile.read(str(chunk_file))
                # Ensure float32
                if chunk_data.dtype == np.int16:
                    chunk_data = chunk_data.astype(np.float32) / 32768.0
                elif chunk_data.dtype == np.int32:
                    chunk_data = chunk_data.astype(np.float32) / 2147483648.0
                chunks.append(chunk_data)
            except Exception as e:
                logger.warning(f"Failed to read chunk {chunk_path}: {e}")
    
    if not chunks:
        raise HTTPException(status_code=404, detail="No valid chunks found")
    
    # Concatenate all chunks
    merged = np.concatenate(chunks)
    
    # Convert to int16 for WAV output
    merged_int16 = (merged * 32767).astype(np.int16)
    
    # Save to buffer using scipy
    buffer = BytesIO()
    wavfile.write(buffer, sr, merged_int16)
    buffer.seek(0)
    
    filename = f"merged_{Path(file_result.filename).stem}.wav"
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="audio/wav",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


@app.get("/download/chunk/{task_id}/{chunk_filename}")
async def download_chunk(task_id: str, chunk_filename: str):
    """Download individual audio chunk by filename."""
    if task_id not in _task_results:
        raise HTTPException(status_code=404, detail="Task not found")
    
    # Find the chunk in task temp directory
    task_temp_dir = Path(settings.VAD_TEMP_DIR) / task_id
    chunk_path = task_temp_dir / chunk_filename
    
    if not chunk_path.exists():
        raise HTTPException(status_code=404, detail="Chunk file not found")
    
    # Read and return the chunk
    with open(chunk_path, "rb") as f:
        content = f.read()
    
    return StreamingResponse(
        iter([content]),
        media_type="audio/wav",
        headers={"Content-Disposition": f"attachment; filename={chunk_filename}"}
    )


@app.get("/config")
async def get_config():
    """Get current default configuration."""
    return {
        "threshold": settings.VAD_THRESHOLD,
        "min_speech_duration_ms": settings.VAD_MIN_SPEECH_DURATION_MS,
        "min_silence_duration_ms": settings.VAD_MIN_SILENCE_DURATION_MS,
        "speech_pad_ms": settings.VAD_SPEECH_PAD_MS,
        "device": str(get_device()) if is_model_loaded() else "not loaded",
        "model_path": settings.VAD_MODEL_PATH,
        "sample_rate": settings.VAD_SAMPLE_RATE,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.VAD_HOST,
        port=settings.VAD_PORT,
        reload=True,
    )
