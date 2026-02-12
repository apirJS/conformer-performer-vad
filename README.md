# Conformer-Performer: An Efficient Architecture for Voice Activity Detection

This repository contains the source code for the paper **"Conformer-Performer: An Efficient Architecture for Voice Activity Detection"**.

📄 **Paper**: [Read the PDF](docs/69.Conformer-Performer+An+Efficient+Architecture+for+Voice+Activity+Detection+2857-2870.pdf) | [DOI: 10.58526/jsret.v4i4.979](https://doi.org/10.58526/jsret.v4i4.979)

## Demo

![Web Demo](images/page.png)

## Models

Pre-trained models are available in the [Releases](../../releases) section.

| Model               | Size | Description                               |
| ------------------- | ---- | ----------------------------------------- |
| `full.safetensors`  | ~5MB | Best accuracy, standard model             |
| `small.safetensors` | ~2MB | Faster inference, slightly lower accuracy |

### Setup

1. Create a `models` directory in `server/`:
   ```bash
   mkdir -p server/models
   ```
2. Download the `.safetensors` files and place them in `server/models/`.

**Docker Configuration:**

If using Docker, map the models directory and update the environment variable in `docker-compose.yml` under the `vad-server` service:

```yaml
volumes:
  - ./server/models:/app/models:ro
environment:
  - VAD_MODEL_PATH=/app/models/full.safetensors
```

## Quick Start (Docker)

The easiest way to run the project is using Docker Compose.

```bash
docker-compose up --build
```

- **Client**: [http://localhost:3000](http://localhost:3000)
- **Server API**: [http://localhost:8000/docs](http://localhost:8000/docs)

## Manual Setup

If you prefer to run the components separately:

### Server (Python)

Requires Python 3.10+ (3.12 recommended). We recommend using [uv](https://github.com/astral-sh/uv) for dependency management, but standard pip works too.

**System Requirements:**

- `libsndfile1` (Linux: `sudo apt install libsndfile1`, macOS: `brew install libsndfile`)

**Run Server:**

```bash
cd server

# Install dependencies
uv pip install -r pyproject.toml
# OR with pip
# pip install build && pip install .

# Run the server
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

_Note: Ensure `best_model.pth` is present in the `server` directory._

### Client (Web)

Requires Node.js 20+ or [Bun](https://bun.sh/).

```bash
cd client

# Install dependencies
bun install

# Run in development mode
bun run dev --host
```

## Citation

If you use this code in your research, please cite our paper:

```bibtex
@article{jsret.v4i4.979,
  title={Conformer-Performer: An Efficient Architecture for Voice Activity Detection},
  url={https://doi.org/10.58526/jsret.v4i4.979},
  doi={10.58526/jsret.v4i4.979},
  journal={JSRET},
  year={2024}
}
```
