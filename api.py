from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from htr_core.service import HTRService
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Alusta palvelu
    service = HTRService(language="Finnish")
    await service.start()
    app.state.htr_service = service
    yield
    # Lopeta palvelu
    await service.stop()

app = FastAPI(lifespan=lifespan)

@app.post("/process")
async def process_image(file: UploadFile = File(...)):
    service: HTRService = app.state.htr_service
    img_bytes = await file.read()
    
    try:
        result = await service.process_image(image_input=img_bytes)
        if result["status"] == "skipped":
            return {"message": "Already exists", "text": result["text"]}
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8081)