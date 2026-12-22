"""Unified local/remote service for Tprior, BGE-M3, TIPS, Qwen3-VL-2B, and Neo4j health.

Start Neo4j first, configure Utils/config.json (tools section), then run this
file once.
"""

from __future__ import annotations

import asyncio
import atexit
import hashlib
import io
import queue
import shutil
import socket
import subprocess
import sys
import threading
import warnings
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from llama_index.core import PropertyGraphIndex, Settings
from llama_index.core.llms import MockLLM
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
from neo4j import GraphDatabase
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

warnings.filterwarnings("ignore")

TOOLS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TOOLS_DIR.parent
TIPS_DIR = TOOLS_DIR / "Tcrop" / "TipsV2-ZALD"
for path in (PROJECT_ROOT, TOOLS_DIR, TIPS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import Test_one as tips

from Utils.config import tool_settings

CONFIG = tool_settings()


def _config(name: str, default=None, *, required=False):
    value = CONFIG.get(name, default)
    if required and (value is None or value == ""):
        raise ValueError(f"Missing required service configuration: {name}")
    return value


def _config_path(name: str, default: str) -> Path:
    path = Path(_config(name, default)).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _config_bool(name: str, default: bool = False) -> bool:
    value = _config(name, default)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


SERVICE_HOST = str(_config("RECOG_SERVICE_HOST", "0.0.0.0"))
SERVICE_PORT = int(_config("RECOG_SERVICE_PORT", 8001))
BGE_MODEL_PATH = _config_path(
    "BGE_MODEL_PATH", "hugging_face_cache/models--BAAI--bge-m3"
)
BGE_DEVICE = str(_config("BGE_DEVICE", "cuda"))
BGE_BATCH_SIZE = max(1, int(_config("BGE_BATCH_SIZE", 16)))
TIPS_MODEL_PATH = _config_path("TIPS_MODEL_PATH", "hugging_face_cache/tipsv2-l14")
TIPS_CONFIG_PATH = _config_path(
    "TIPS_CONFIG_PATH",
    "Tools/Tcrop/TipsV2-ZALD/weights/best_zero_shot_config.json",
)
TIPS_CHECKPOINT_PATH = _config_path(
    "TIPS_CHECKPOINT_PATH", "Tools/Tcrop/TipsV2-ZALD/weights/best.pth"
)
TIPS_DEVICE = str(_config("TIPS_DEVICE", "cuda"))
TIPS_MAX_CONCURRENCY = max(1, int(_config("TIPS_MAX_CONCURRENCY", 2)))
QWEN3_VL_2B_MODEL_PATH = _config_path(
    "QWEN3_VL_2B_MODEL_PATH",
    "hugging_face_cache/Qwen3-VL-2B-Instruct",
)
QWEN3_VL_2B_MODEL_NAME = str(_config("QWEN3_VL_2B_MODEL_NAME", "Qwen3-VL-2B-Instruct"))
QWEN3_VL_2B_SERVICE_PORT = int(_config("QWEN3_VL_2B_SERVICE_PORT", 8002))
QWEN3_VL_2B_SERVICE_URL = str(
    _config(
        "QWEN3_VL_2B_SERVICE_URL",
        f"http://127.0.0.1:{QWEN3_VL_2B_SERVICE_PORT}/v1",
    )
)
QWEN3_VL_2B_START_LOCAL = _config_bool("QWEN3_VL_2B_START_LOCAL", True)
QWEN3_VL_2B_GPU_MEMORY_UTILIZATION = float(
    _config("QWEN3_VL_2B_GPU_MEMORY_UTILIZATION", 0.6)
)
QWEN3_VL_2B_MAX_MODEL_LEN = int(_config("QWEN3_VL_2B_MAX_MODEL_LEN", 4096))
MAX_IMAGE_BYTES = int(_config("SERVICE_MAX_IMAGE_BYTES", 25 * 1024 * 1024))
MAX_IMAGE_PIXELS = int(_config("SERVICE_MAX_IMAGE_PIXELS", 40_000_000))
TPRIOR_GATE_SCORE = float(_config("TPRIOR_GATE_SCORE", 0.7))


def _neo4j_config() -> dict[str, str]:
    config = {
        "uri": str(_config("NEO4J_URI", "bolt://127.0.0.1:7687")),
        "username": str(_config("NEO4J_USERNAME", "neo4j")),
        "password": str(_config("NEO4J_PASSWORD", required=True)),
        "database": str(_config("NEO4J_DATABASE", "neo4j")),
    }
    return config


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class ServiceState:
    embed_model: Any
    retriever: Any
    neo4j_driver: Any
    neo4j_database: str
    tips_model: Any
    prompt_learner: Any
    tips_device: torch.device
    tips_crop_config: Any
    tips_metadata: dict[str, Any]
    embedding_lock: threading.Lock
    tips_streams: queue.Queue[torch.cuda.Stream]


STATE: ServiceState | None = None

QWEN3_VL_2B_PROCESS: subprocess.Popen | None = None


def _port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _stop_qwen_server() -> None:
    """Stop the Qwen3-VL-2B vLLM subprocess started by this service."""
    global QWEN3_VL_2B_PROCESS
    if QWEN3_VL_2B_PROCESS is not None and QWEN3_VL_2B_PROCESS.poll() is None:
        QWEN3_VL_2B_PROCESS.terminate()
        try:
            QWEN3_VL_2B_PROCESS.wait(timeout=5)
        except subprocess.TimeoutExpired:
            QWEN3_VL_2B_PROCESS.kill()
            QWEN3_VL_2B_PROCESS.wait(timeout=5)
    QWEN3_VL_2B_PROCESS = None


def _start_qwen_server() -> None:
    """Start a local vLLM OpenAI server for Qwen3-VL-2B when enabled.

    The process stays alive and keeps the model resident in VRAM until the
    unified service exits, so each Tprior compression call reuses the already
    loaded model instead of reloading it.
    """
    global QWEN3_VL_2B_PROCESS

    if not QWEN3_VL_2B_START_LOCAL:
        return
    if QWEN3_VL_2B_PROCESS is not None and QWEN3_VL_2B_PROCESS.poll() is None:
        return
    if _port_in_use(QWEN3_VL_2B_SERVICE_PORT):
        return
    if not QWEN3_VL_2B_MODEL_PATH.is_dir():
        raise FileNotFoundError(
            f"Qwen3-VL-2B-Instruct model directory not found: {QWEN3_VL_2B_MODEL_PATH}"
        )

    vllm_bin = shutil.which("vllm")
    if not vllm_bin:
        print(
            "Warning: vllm not found on PATH; Qwen3-VL-2B local server is not started. "
            "Set QWEN3_VL_2B_SERVICE_URL to an already running remote service if needed.",
            flush=True,
        )
        return

    log_dir = TOOLS_DIR / "results"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "qwen3_vl_2b_vllm.log"
    log_file = open(log_path, "ab", buffering=0)
    command = [
        vllm_bin,
        "serve",
        str(QWEN3_VL_2B_MODEL_PATH.resolve()),
        "--host",
        SERVICE_HOST,
        "--port",
        str(QWEN3_VL_2B_SERVICE_PORT),
        "--served-model-name",
        QWEN3_VL_2B_MODEL_NAME,
        "--trust-remote-code",
        "--enforce-eager",
        "--gpu-memory-utilization",
        str(QWEN3_VL_2B_GPU_MEMORY_UTILIZATION),
        "--max-model-len",
        str(QWEN3_VL_2B_MAX_MODEL_LEN),
    ]
    QWEN3_VL_2B_PROCESS = subprocess.Popen(
        command,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    log_file.close()
    atexit.register(_stop_qwen_server)
    print(
        f"Starting Qwen3-VL-2B vLLM server on port {QWEN3_VL_2B_SERVICE_PORT} "
        f"(pid {QWEN3_VL_2B_PROCESS.pid}); log: {log_path}",
        flush=True,
    )


def _load_tips():
    if TIPS_DEVICE != "cuda":
        raise RuntimeError("TIPS_DEVICE must be cuda for the unified service")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required but is not available")

    tips.MODEL_PATH = TIPS_MODEL_PATH.resolve()
    if TIPS_CONFIG_PATH.is_file():
        config, crop_config = tips.configure_strict_zero_shot(TIPS_CONFIG_PATH)
        # config.json is authoritative when the project is relocated.
        tips.MODEL_PATH = TIPS_MODEL_PATH.resolve()
        checkpoint = Path(config["_resolved_checkpoint"])
        config_sha256 = config["_config_sha256"]
        protocol = config["protocol"]
        selected_epoch = config.get("selected_epoch")
        seed = int(config.get("seed", 0))
    else:
        if not TIPS_CHECKPOINT_PATH.is_file():
            raise FileNotFoundError(
                f"TIPS config/checkpoint not found: {TIPS_CONFIG_PATH}, "
                f"{TIPS_CHECKPOINT_PATH}"
            )
        tips.CHECKPOINT_PATH = TIPS_CHECKPOINT_PATH.resolve()
        checkpoint = tips.CHECKPOINT_PATH
        crop_config = tips.CandidateCropConfig()
        config_sha256 = None
        protocol = "checkpoint_fallback_unvalidated"
        state = tips.load_checkpoint(checkpoint, torch.device("cpu"))
        selected_epoch = int(state.get("epoch", 0))
        seed = 0

    if not tips.MODEL_PATH.is_dir():
        raise FileNotFoundError(f"TIPS model directory not found: {tips.MODEL_PATH}")
    device = torch.device(TIPS_DEVICE)
    model, prompt_learner = tips.build_models(device)
    metadata = {
        "protocol": protocol,
        "config": str(TIPS_CONFIG_PATH.resolve())
        if TIPS_CONFIG_PATH.is_file()
        else None,
        "config_sha256": config_sha256,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": _sha256_file(checkpoint),
        "model_path": str(tips.MODEL_PATH.resolve()),
        "image_size": tips.IMAGE_SIZE,
        "candidate_crop_config": asdict(crop_config),
        "selected_epoch": selected_epoch,
        "seed": seed,
    }
    return model, prompt_learner, device, crop_config, metadata


def _build_state() -> ServiceState:
    if BGE_DEVICE != "cuda":
        raise RuntimeError("BGE_DEVICE must be cuda for the unified service")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required but is not available")
    if not BGE_MODEL_PATH.is_dir():
        raise FileNotFoundError(f"BGE-M3 model directory not found: {BGE_MODEL_PATH}")
    if not QWEN3_VL_2B_MODEL_PATH.is_dir():
        raise FileNotFoundError(
            f"Qwen3-VL-2B-Instruct model directory not found: {QWEN3_VL_2B_MODEL_PATH}"
        )

    neo4j = _neo4j_config()
    driver = GraphDatabase.driver(
        neo4j["uri"], auth=(neo4j["username"], neo4j["password"])
    )
    driver.verify_connectivity()

    embed_model = HuggingFaceEmbedding(
        model_name=str(BGE_MODEL_PATH.resolve()),
        device="cuda",
        embed_batch_size=BGE_BATCH_SIZE,
    )
    Settings.embed_model = embed_model
    Settings.chunk_size = 512
    Settings.llm = MockLLM()
    graph_store = Neo4jPropertyGraphStore(
        username=neo4j["username"],
        password=neo4j["password"],
        url=neo4j["uri"],
        database=neo4j["database"],
    )
    index = PropertyGraphIndex.from_existing(
        property_graph_store=graph_store,
        embed_model=embed_model,
    )
    retriever = index.as_retriever(include_text=True, similarity_top_k=3)
    model, prompt_learner, device, crop_config, metadata = _load_tips()
    # One shared read-only model can serve multiple requests. Distinct CUDA
    # streams allow kernels from worker threads to overlap, while the bounded
    # pool prevents unbounded activation-memory growth.
    tips_streams: queue.Queue[torch.cuda.Stream] = queue.Queue(
        maxsize=TIPS_MAX_CONCURRENCY
    )
    for _ in range(TIPS_MAX_CONCURRENCY):
        tips_streams.put(torch.cuda.Stream(device=device))
    metadata["max_concurrency"] = TIPS_MAX_CONCURRENCY
    return ServiceState(
        embed_model=embed_model,
        retriever=retriever,
        neo4j_driver=driver,
        neo4j_database=neo4j["database"],
        tips_model=model,
        prompt_learner=prompt_learner,
        tips_device=device,
        tips_crop_config=crop_config,
        tips_metadata=metadata,
        embedding_lock=threading.Lock(),
        tips_streams=tips_streams,
    )


@asynccontextmanager
async def lifespan(_: FastAPI):
    global STATE
    STATE = await asyncio.to_thread(_build_state)
    try:
        yield
    finally:
        if STATE is not None:
            STATE.neo4j_driver.close()
        STATE = None


app = FastAPI(
    title="RecogAgent Unified Service",
    version="1.0.0",
    lifespan=lifespan,
)


def _state() -> ServiceState:
    if STATE is None:
        raise HTTPException(status_code=503, detail="Models are not ready")
    return STATE


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=32)


def _retrieve(query: str) -> str:
    state = _state()
    with state.embedding_lock:
        nodes = state.retriever.retrieve(query)
    filtered = []
    for index, node_with_score in enumerate(nodes, 1):
        score = float(node_with_score.score or 0.0)
        if score < TPRIOR_GATE_SCORE:
            continue
        filtered.append(
            f"Evidence {index} (Similarity Score: {score:.2f}):\n"
            f"{node_with_score.node.text}"
        )
    if not nodes:
        return f"[KG Service Info] No semantic matches found for: '{query}'."
    if not filtered:
        return (
            "[KG Service Gated] Matched node confidence scores were all below "
            f"{TPRIOR_GATE_SCORE} tolerance limit."
        )
    return "[GraphRAG Prior Recall]:\n" + "\n\n".join(filtered)


@app.post("/retrieve")
async def retrieve(request: QueryRequest):
    try:
        data = await asyncio.to_thread(_retrieve, request.query.strip())
        return {"status": "success", "data": data}
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


def _embed(texts: list[str]):
    state = _state()
    with state.embedding_lock:
        return state.embed_model.get_text_embedding_batch(texts)


@app.post("/embed")
async def embed(request: EmbedRequest):
    if any(not text.strip() for text in request.texts):
        raise HTTPException(status_code=422, detail="Embedding texts cannot be empty")
    embeddings = await asyncio.to_thread(_embed, request.texts)
    return {"model": "BAAI/bge-m3", "embeddings": embeddings}


def _tips_analyze(image_bytes: bytes, seed: int):
    state = _state()
    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            source.load()
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise ValueError("Image pixel count exceeds SERVICE_MAX_IMAGE_PIXELS")
            original = source.convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(f"Invalid image: {error}") from error

    candidates = []
    processed_original = None
    try:
        # Preprocessing and postprocessing are CPU work and do not occupy a
        # scarce CUDA slot. The model and prompt learner are eval-only/read-only.
        processed_original, image_tensor = tips.preprocess_pil_image(original)
        stream = state.tips_streams.get()
        try:
            # The endpoint keeps `seed` for API compatibility. This strict
            # eval path contains no stochastic operation, so mutating PyTorch's
            # process-global RNG per concurrent request would be both needless
            # and racy.
            _ = seed
            with torch.cuda.device(state.tips_device), torch.cuda.stream(stream):
                anomaly_map, score = tips.infer_with_patch_max(
                    image_tensor,
                    state.tips_model,
                    state.prompt_learner,
                    state.tips_device,
                )
            stream.synchronize()
        finally:
            state.tips_streams.put(stream)
        candidates = tips.generate_candidate_patches(
            processed_original,
            anomaly_map,
            state.tips_crop_config,
        )
        serializable_candidates = [
            {key: value for key, value in candidate.items() if key != "image"}
            for candidate in candidates
        ]
        return {
            "score": float(score),
            "original_size": list(original.size),
            "candidates": serializable_candidates,
        }
    finally:
        original.close()
        if processed_original is not None:
            processed_original.close()
        for candidate in candidates:
            candidate["image"].close()


@app.post("/tips/analyze")
async def tips_analyze(
    request: Request,
    seed: int = Query(default=0, ge=0, lt=2**31),
):
    image_bytes = await request.body()
    if not image_bytes:
        raise HTTPException(status_code=422, detail="Image body is empty")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds size limit")
    try:
        return await asyncio.to_thread(_tips_analyze, image_bytes, seed)
    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@app.get("/tips/metadata")
async def tips_metadata():
    return _state().tips_metadata


@app.get("/neo4j/health")
async def neo4j_health():
    state = _state()

    def check():
        with state.neo4j_driver.session(database=state.neo4j_database) as session:
            return session.run("RETURN 1 AS ok").single()["ok"]

    return {"status": "ok", "result": await asyncio.to_thread(check)}


@app.get("/qwen/health")
async def qwen_health():
    return {
        "status": "ok",
        "model": QWEN3_VL_2B_MODEL_NAME,
        "model_path": str(QWEN3_VL_2B_MODEL_PATH.resolve()),
        "service_url": QWEN3_VL_2B_SERVICE_URL,
        "service_port": QWEN3_VL_2B_SERVICE_PORT,
        "start_local": QWEN3_VL_2B_START_LOCAL,
        "local_process_alive": (
            QWEN3_VL_2B_PROCESS is not None and QWEN3_VL_2B_PROCESS.poll() is None
        ),
    }


@app.get("/health")
async def health():
    state = _state()
    return {
        "status": "ok",
        "bge_device": "cuda",
        "tips_device": str(state.tips_device),
        "tips_max_concurrency": TIPS_MAX_CONCURRENCY,
        "service": {"host": SERVICE_HOST, "port": SERVICE_PORT},
        "neo4j": {"http_port": 7474, "bolt_port": 7687},
        "qwen3_vl_2b": {
            "model": QWEN3_VL_2B_MODEL_NAME,
            "model_path": str(QWEN3_VL_2B_MODEL_PATH.resolve()),
            "service_url": QWEN3_VL_2B_SERVICE_URL,
            "service_port": QWEN3_VL_2B_SERVICE_PORT,
            "start_local": QWEN3_VL_2B_START_LOCAL,
        },
    }


if __name__ == "__main__":
    # Start Qwen3-VL-2B once so the model stays resident in VRAM.
    _start_qwen_server()
    # Keep one worker: additional workers duplicate both CUDA models in VRAM.
    uvicorn.run(app, host=SERVICE_HOST, port=SERVICE_PORT, log_level="info")
