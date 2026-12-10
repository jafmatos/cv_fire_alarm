from training.config import EXIST_OK, OPTIMIZER, SAVE_PERIOD, DEVICE, NUM_WORKERS, PATIENCE, BATCH_SIZE, DATASET_YAML, IMAGE_SIZE, NUM_EPOCHS, TRAIN_DIRNAME, PROJECT_DIR
import torch
from ultralytics import YOLO


def train():
    model = YOLO("yolov8s-seg.pt")

    results = model.train(
        data=DATASET_YAML,
        epochs=NUM_EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        patience=PATIENCE,
        workers=NUM_WORKERS,
        device=DEVICE,
        save_period=SAVE_PERIOD,
        project=str(PROJECT_DIR),
        name=TRAIN_DIRNAME,
        optimizer=OPTIMIZER,
        exist_ok=EXIST_OK,
        save=True,
        verbose=True,
        resume=True
    )

    print("Treinamento finalizado com sucesso!")
    print(f"Melhores pesos salvos em: {results.save_dir}/weights/best.pt")


if __name__ == "__main__":
    if DEVICE == 0:
        torch.cuda.set_per_process_memory_fraction(0.80, device=DEVICE)

    train()
