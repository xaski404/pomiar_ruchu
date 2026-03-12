import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont

# --- KONFIGURACJA (Tu możesz poszaleć) ---
VIDEO_PATH = r"C:\Users\askik\Desktop\AI_PYTHON\filmik_auta.mp4"  # Twoja ścieżka do filmu
MODEL_ID = "yolov8n.pt"           # Model 'nano' - najszybszy do testów
CLASSES_OF_INTEREST = [1, 2, 3, 5, 7]  # rowery (1), auta (2), motocykle (3), busy (5), ciężarówki (7)

# ROI Polygon - Wirtualna Pętla Indukcyjna (Tripwire)
ROI_POINTS = np.array([
    [100, 750], [1460, 750], [1460, 850], [100, 850]
])

def draw_overlay(frame, counts, total_count):
    # Wymiary i pozycje panelu
    x, y = 20, 20
    w, h = 330, 200
    
    # Tworzymy kopię obrazu dla nałożenia przezroczystości (Baza geometryczna nadal w OpenCV)
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 0, 0), -1)
    alpha = 0.6
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    
    # --- RYSOWANIE TEKSTU Z EMOTIKONAMI PRZEZ PIL ---
    # Konwersja klatki BGR (OpenCV) na RGB (Pillow)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(pil_image)
    
    # Załadowanie czcionki systemowej obsługującej Emojis (Windows)
    try:
        font_title = ImageFont.truetype("seguiemj.ttf", 26)
        font_text = ImageFont.truetype("seguiemj.ttf", 20)
    except IOError:
        font_title = ImageFont.load_default()
        font_text = ImageFont.load_default()
        
    # Napisy
    draw.text((x + 20, y + 10), "ZLICZONE POJAZDY", font=font_title, fill=(255, 255, 255))
    
    y_offset = y + 55
    for label, count in counts.items():
        text = f"{label}: {count}"
        draw.text((x + 20, y_offset), text, font=font_text, fill=(220, 220, 220))
        y_offset += 32
        
    # Konwersja z powrotem na format natywny OpenCV (BGR)
    frame_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    
    return frame_bgr

def main():
    # 1. Inicjalizacja modelu i generatora klatek
    model = YOLO(MODEL_ID)
    video_info = sv.VideoInfo.from_video_path(VIDEO_PATH)
    frames_generator = sv.get_video_frames_generator(VIDEO_PATH)

    # 2. Inicjalizacja narzędzi Supervision (Optymalizacja pod ITS/Okluzje)
    tracker = sv.ByteTrack(
        track_activation_threshold=0.25, 
        lost_track_buffer=60, 
        minimum_matching_threshold=0.8, 
        frame_rate=video_info.fps
    )
    
    zone = sv.PolygonZone(
        polygon=ROI_POINTS, 
        triggering_anchors=[sv.Position.BOTTOM_CENTER]
    )
    
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()
    zone_annotator = sv.PolygonZoneAnnotator(zone=zone, color=sv.Color.RED, thickness=4)
    heatmap_annotator = sv.HeatMapAnnotator()
    trace_annotator = sv.TraceAnnotator()
    blur_annotator = sv.BlurAnnotator()   # Anonimizator ludzi

    # Zbiór unikalnych tracker_id, które weszły w strefę ROI
    counted_tracker_ids = set()
    
    # Inicjalizacja liczników dla konkretnych klas (klucze ze znakami emoji)
    counts = {
        "🚗 Osobowe (Car)": 0,
        "🚚 Ciezarowe (Truck)": 0,
        "🚌 Autobusy (Bus)": 0,
        "🚲 Rowery (Bicycle)": 0
    }

    print(f"Rozpoczynam analizę wideo z czcionką Emoji PIL: {VIDEO_PATH}...")

    # 3. Pętla przetwarzania
    for frame in frames_generator:
        results = model(frame, verbose=False)[0]
        all_detections = sv.Detections.from_ultralytics(results)
        
        annotated_frame = frame.copy()
        
        # --- KROK ANONIMIZACJI (Wydzielamy osoby: class_id == 0) ---
        person_detections = all_detections[all_detections.class_id == 0]
        if len(person_detections) > 0:
            annotated_frame = blur_annotator.annotate(scene=annotated_frame, detections=person_detections)

        # Filtrowanie po klasach (zostawiamy tylko interesujace nas pojazdy)
        detections = all_detections[np.isin(all_detections.class_id, CLASSES_OF_INTEREST)]
        
        # Tracking (ByteTrack)
        detections = tracker.update_with_detections(detections)
        
        # Sprawdzenie strefy ROI — zlicz unikalne obiekty i filtruj po klasach
        is_in_zone = zone.trigger(detections=detections)
        
        if detections.tracker_id is not None and len(detections.tracker_id) > 0:
            for class_id, tracker_id, inside in zip(detections.class_id, detections.tracker_id, is_in_zone):
                if inside:
                    if tracker_id not in counted_tracker_ids:
                        counted_tracker_ids.add(tracker_id)
                        # Rozbicie na klasy według specyfikacji AISP / GPR
                        if class_id == 2:
                            counts["🚗 Osobowe (Car)"] += 1
                        elif class_id == 7:
                            counts["🚚 Ciezarowe (Truck)"] += 1
                        elif class_id == 5:
                            counts["🚌 Autobusy (Bus)"] += 1
                        elif class_id == 1:
                            counts["🚲 Rowery (Bicycle)"] += 1
        
        # Przygotowanie wizualizacji
        annotated_frame = heatmap_annotator.annotate(scene=annotated_frame, detections=detections)
        annotated_frame = trace_annotator.annotate(scene=annotated_frame, detections=detections)
        annotated_frame = box_annotator.annotate(scene=annotated_frame, detections=detections)
        
        # Dynamiczne etykiety dla samej ramki (Klasa + ID)
        labels = [
            f"#{tracker_id} {model.model.names[class_id]}"
            for class_id, tracker_id 
            in zip(detections.class_id, detections.tracker_id)
        ]
        annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
        
        # Rysowanie strefy ROI
        annotated_frame = zone_annotator.annotate(scene=annotated_frame)

        # Rysowanie estetycznego panelu analitycznego (HUD)
        annotated_frame = draw_overlay(annotated_frame, counts, len(counted_tracker_ids))

        # Wyświetlanie wyników
        cv2.imshow("AISP Prototype - YOLOv8 + Supervision", annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()
    print("Analiza zakończona.")
    for label, count in counts.items():
        print(f"  {label}: {count}")
    print(f"  Unikalnych obiektów (ruchomych) w ROI ogółem: {len(counted_tracker_ids)}")

if __name__ == "__main__":
    main()
