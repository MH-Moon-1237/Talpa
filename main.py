from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import pillow_heif
import base64
import io
import os
from dotenv import load_dotenv
from pathlib import Path
import uuid
from datetime import datetime
import httpx
from fastapi import Body
from fastapi.responses import StreamingResponse
import httpx, asyncio

# =========================
# Setup
# =========================
load_dotenv()
pillow_heif.register_heif_opener()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY not found")

app = FastAPI(title="Toon Avatar Generator API", version="FINAL")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ORIGINAL_IMAGES = Path("original_images")
CARTOON_IMAGES = Path("cartoon_images")
ORIGINAL_IMAGES.mkdir(exist_ok=True)
CARTOON_IMAGES.mkdir(exist_ok=True)

MAX_IMAGE_SIZE = 5 * 1024 * 1024

TOON_PROMPT = """
Create a flat vector-style cartoon avatar inspired by ToonApp,
while STRICTLY preserving the exact facial identity of the provided reference image.

The face must closely match the reference photo:
– Same head shape and proportions
– Same forehead height and wrinkles
– Same eyebrow thickness and curve
– Same eye shape, eye spacing, and relaxed eyelids
– Same nose shape and width
– Same smile, lip shape, and expression
– Same beard shape, beard density, and beard color
– Same ear size and placement

Do NOT alter or beautify the face.
Do NOT make the face generic or idealized.
The person must be instantly recognizable as the same individual.

Style rules:
– Clean vector outlines
– Smooth skin
– Minimal soft shading only
– No gradients
– No realistic skin texture
– Flat uniform colors
– Crisp vector illustration
– ToonApp realistic mode style

Add a very subtle glow to the eyes or face.
Background: solid bright yellow.
Professional, friendly, realistic-toon avatar.

"""

# =========================
# Endpoints
# =========================

@app.get("/health")
async def health():
    return {"status": "ok"}

from fastapi import UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse
from PIL import Image
import io, base64, uuid
from datetime import datetime
import httpx, asyncio

@app.post("/generate-cartoon")
async def generate_cartoon(
    image: UploadFile = File(...)
):
    # 1️⃣ Validate image type
    if image.content_type not in {
        "image/jpeg",
        "image/png",
        "image/jpg",
        "image/heic",
        "image/heif"
    }:
        raise HTTPException(status_code=400, detail="Invalid image type")

    # 2️⃣ Read image
    image_bytes = await image.read()
    if len(image_bytes) > MAX_IMAGE_SIZE:
        raise HTTPException(status_code=400, detail="Image too large")
    
    # 3️⃣ Load image
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    # 4️⃣ Convert to PNG buffer
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    image_id = f"{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

    # 5️⃣ Call OpenAI
    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            response = await client.post(
                "https://api.openai.com/v1/images/edits",
                headers={
                    "Authorization": f"Bearer {OPENAI_API_KEY}"
                },
                files={
                    "image": ("image.png", buf, "image/png")
                },
                data={
                    "model": "gpt-image-1",
                    "prompt": TOON_PROMPT,
                    "size": "1024x1024"
                }
            )
    except asyncio.CancelledError:
        print("⚠️ Client disconnected")
        raise
    except Exception as e:
        print("❌ OpenAI request failed:", e)
        raise HTTPException(status_code=500, detail="Image generation failed")

    if response.status_code != 200:
        print(response.text)
        raise HTTPException(status_code=500, detail="OpenAI image generation failed")

    # 6️⃣ Decode image
    result = response.json()
    cartoon_bytes = base64.b64decode(result["data"][0]["b64_json"])

    # 7️⃣ Stream image + metadata back
    return StreamingResponse(
        io.BytesIO(cartoon_bytes),
        media_type="image/png",
        headers={
            "X-Image-Id": image_id,
        }
    )


    






