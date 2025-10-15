from rest_framework.decorators import api_view
from rest_framework.response import Response
from ultralytics import YOLO
from PIL import Image

# === Load model sekali di awal ===
MODEL_PATH = "model/model2.pt"
model = YOLO(MODEL_PATH)

@api_view(['POST'])
def detect_image(request):
    image_file = request.FILES.get('image')
    if not image_file:
        return Response({"error": "No image uploaded"}, status=400)

    try:
        # Buka gambar dengan PIL
        image = Image.open(image_file)

        # Prediksi dengan YOLO
        results = model.predict(image, conf=0.60)
        result = results[0]

        detected = []
        for box in result.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            confidence = float(box.conf[0])
            detected.append({
                "label": label,
                "confidence": round(confidence, 2)
            })

        return Response({"detections": detected})
    
    except Exception as e:
        return Response({"error": str(e)}, status=400)

    return Response({"error": "Unknown error"}, status=500) 