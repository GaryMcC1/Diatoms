import torch
import torchvision
from ultralytics import YOLO

def main():
    # Load a pretrained model (recommended)
    model = YOLO("yolo11m.pt")  # nano version (fastest) m p x o

    # Train the model
    model.train(
        #data="Diatom_dataset/data.yaml",
        data="initial_dataset_split/data.yaml",
        epochs=100,
        imgsz=640,
        batch=16,
        save_period=5
    )

    metrics = model.val()
    #print(metrics)

    #results = model.predict("Diatom_dataset/test/images", save=True, verbose=False)
    results = model.predict("initial_dataset_split/test/images", save=True, verbose=False)


if __name__ == "__main__":
    main()
