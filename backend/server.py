import asyncio
import os
import shutil
import tempfile
import uuid
from collections import OrderedDict
from fastapi import FastAPI, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from analyzer import analyze_stream
from core.config import MAX_JOBS

app = FastAPI()
UPLOADS: OrderedDict[str, dict] = OrderedDict()
_STREAM_END = object()


def _prune_uploads() -> None:
    while len(UPLOADS) > MAX_JOBS:
        _, old = UPLOADS.popitem(last=False)
        if os.path.exists(old["path"]):
            try:
                os.remove(old["path"])
            except OSError:
                pass


@app.post("/api/upload")
async def upload_video(file: UploadFile, mode: str = Form("double")):
    if mode not in ("single", "double"):
        raise HTTPException(status_code=400, detail="Chế độ thi đấu phải là single hoặc double")

    jid = uuid.uuid4().hex[:8]
    safe_name = os.path.basename(file.filename or "video.mp4")
    path = os.path.join(tempfile.gettempdir(), f"{jid}_{safe_name}")

    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    UPLOADS[jid] = {"path": path, "mode": mode}
    _prune_uploads()
    return {"id": jid}


@app.websocket("/ws/stream/{jid}")
async def stream_analysis(websocket: WebSocket, jid: str):
    await websocket.accept()
    item = UPLOADS.pop(jid, None)
    if item is None or not os.path.exists(item["path"]):
        await websocket.send_json({"type": "error", "error": "Không tìm thấy video cần xử lý"})
        await websocket.close()
        return

    path = item["path"]
    mode = item["mode"]
    gen = analyze_stream(path, mode=mode)

    try:
        while True:
            packet = await asyncio.to_thread(next, gen, _STREAM_END)
            if packet is _STREAM_END:
                break
            await websocket.send_json(packet)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_json({"type": "error", "error": str(e)})
        except Exception:
            pass
    finally:
        gen.close()
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass


app.mount(
    "/",
    StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static"), html=True),
    name="ui",
)