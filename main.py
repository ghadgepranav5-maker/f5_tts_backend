from fastapi import FastAPI, Form, File, UploadFile
from fastapi.responses import StreamingResponse
import io
import torch
from f5_tts.model import F5TTSModel  # adjust import if needed

app = FastAPI()

# Load the pretrained model once at startup
# (replace "xtts_v2" with the actual checkpoint name you want to use)
model = F5TTSModel.load_pretrained("xtts_v2")

@app.post("/predict")
async def predict(text: str = Form(...), sample_audio: UploadFile = File(...)):
    # Read the reference audio file
    ref_audio = await sample_audio.read()

    # Generate speech using the model
    wav_bytes = model.synthesize(text=text, reference_audio=ref_audio)

    # Return the audio as a streaming response
    return StreamingResponse(io.BytesIO(wav_bytes), media_type="audio/wav")