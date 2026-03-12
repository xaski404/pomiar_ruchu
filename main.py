import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

# --- KONFIGURACJA (Tu możesz poszaleć) ---
VIDEO_PATH = r"C:\Users\askik\Desktop\AI_PYTHON\filmik_auta.mp4"  # Twoja ścieżka do filmu
MODEL_ID = "yolov8n.pt"           # Model 'nano' - najszybszy do testów
CLASSES_OF_INTEREST = [1, 2, 3, 5, 7]  # rowery (1), auta (2), motocykle (3), busy (5), ciężarówki (7)

# ROI Polygon - Wirtualna Pętla Indukcyjna (Tripwire)
# "Gruba linia" rzucona w poprzek jezdni łapiąca auta i rowery na konkretnym odcinku kamery.
# Omijamy parkingi z boku, skupiamy się na głównym nurcie jezdni.
ROI_POINTS = np.array([
    [100, 750], [1460, 750], [1460, 850], [100, 850]
])

def main():
    # 1. Inicjalizacja modelu i generatora klatek
    model = YOLO(MODEL_ID)
    video_info = sv.VideoInfo.from_video_path(VIDEO_PATH)
    frames_generator = sv.get_video_frames_generator(VIDEO_PATH)

    # 2. Inicjalizacja narzędzi Supervision (Optymalizacja pod ITS/Okluzje)
    # lost_track_buffer zwiększony by nie gubić IDs podczas tymczasowych przesłonięć (np. rowerzysta za autem)
    tracker = sv.ByteTrack(
        track_activation_threshold=0.25, 
        lost_track_buffer=60, 
        minimum_matching_threshold=0.8, 
        frame_rate=video_info.fps
    )
    
    # Strefa ROI z wymaganymi parametrami zabezpieczającymi
    zone = sv.PolygonZone(
        polygon=ROI_POINTS, 
        triggering_anchors=[sv.Position.BOTTOM_CENTER]
    )
    
    # Annotatory (Grafika) + NOWOŚĆ: Blur (Rozmycie) do anonimizacji twarzy
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()
    zone_annotator = sv.PolygonZoneAnnotator(zone=zone, color=sv.Color.RED, thickness=4)
    heatmap_annotator = sv.HeatMapAnnotator()
    trace_annotator = sv.TraceAnnotator() # Pokazuje ścieżkę (VRT vibe)
    blur_annotator = sv.BlurAnnotator()   # Anonimizator

    # Zbiór unikalnych tracker_id, które weszły w strefę ROI
    counted_tracker_ids = set()
    
    # Inicjalizacja liczników ogólnych przed pętlą główną
    auta_suma = 0
    rowery_suma = 0

    print(f"Rozpoczynam analizę: {VIDEO_PATH}...")

    # 3. Pętla przetwarzania
    for frame in frames_generator:
        # Detekcja YOLO (Pobierz wszystko, by wiedzieć gdzie są ludzie)
        results = model(frame, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)
        
        # Sklonuj ramkę, by po niej rysować
        annotated_frame = frame.copy()
        
        # --- KROK ANONIMIZACJI (Wydzielamy osoby: class_id == 0) ---
        person_detections = detections[detections.class_id == 0]
        if len(person_detections) > 0:
            # Nakładamy filtr rozmycia na sylwetki osób
            annotated_frame = blur_annotator.annotate(scene=annotated_frame, detections=person_detections)

        # Filtrowanie klas: Zostawiamy w `detections` TYLKO te klasy, które chcemy liczyć w HUDzie
        detections = detections[np.isin(detections.class_id, CLASSES_OF_INTEREST)]
        
        # Tracking (ByteTrack)
        detections = tracker.update_with_detections(detections)
        
        # Sprawdzenie strefy ROI — zlicz unikalne obiekty i filtruj po klasach
        is_in_zone = zone.trigger(detections=detections)
        
        # Bezpieczna iteracja po trackerze (wymagane obejście dla NoneType lub nagłej utraty trackera)
        if detections.tracker_id is not None and len(detections.tracker_id) > 0:
            for class_id, tracker_id, inside in zip(detections.class_id, detections.tracker_id, is_in_zone):
                if inside:
                    # Jeśli obiekt (BOTTOM_CENTER) jest w strefie i ma nowe ID, dodaj go do odpowiedniej sumy
                    if tracker_id not in counted_tracker_ids:
                        counted_tracker_ids.add(tracker_id)
                        if class_id in [2, 3, 5, 7]:  # Auta, motocykle, ciężarówki
                            auta_suma += 1
                        elif class_id == 1:           # Rowery
                            rowery_suma += 1
        
        # Przygotowanie reszty wizualizacji (dla pojazdów)
        annotated_frame = heatmap_annotator.annotate(scene=annotated_frame, detections=detections)
        annotated_frame = trace_annotator.annotate(scene=annotated_frame, detections=detections)
        annotated_frame = box_annotator.annotate(scene=annotated_frame, detections=detections)
        
        # Dynamiczne etykiety (Klasa + ID)
        labels = [
            f"#{tracker_id} {model.model.names[class_id]}"
            for class_id, tracker_id 
            in zip(detections.class_id, detections.tracker_id)
        ]
        annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
        
        # Rysowanie strefy ROI
        annotated_frame = zone_annotator.annotate(scene=annotated_frame)

        # Wyświetl licznik na ekranie (historyczne unikalne identyfikatory)
        counter_text = f"Przejechalo: Auta [{auta_suma}], Rowery [{rowery_suma}] | W strefie ogolem: {len(counted_tracker_ids)}"
        cv2.putText(annotated_frame, counter_text, (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 3)

        # Wyświetlanie wyników (OpenCV)
        cv2.imshow("AISP Prototype - YOLOv8 + Supervision", annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()
    print(f"Analiza zakończona.")
    print(f"  Przejechało łącznie: Auta: {auta_suma}, Rowery: {rowery_suma}")
    print(f"  Unikalnych obiektów (ruchomych) w ROI: {len(counted_tracker_ids)}")
    print(f"  Tracker IDs: {sorted(counted_tracker_ids)}")

if __name__ == "__main__":
    main()
