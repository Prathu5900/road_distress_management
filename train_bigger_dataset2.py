from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r"E:\CODE\road_distress_smartphone\yolo_runs\road_distress_v14\weights\best.pt")

    model.train(
        data=r"E:\CODE\road_distress_smartphone\merged_dataset2\data.yaml",
        epochs=100,
        imgsz=512,
        augment=True,
        patience=20,
        project=r"E:\CODE\road_distress_smartphone\yolo_runs",
        name="road_distress_v15",
        save=True,
        save_period=5,
        device=0,
        batch=4,
        workers=0
    )