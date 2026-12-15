"""Official two-argument inference entrypoint."""
import argparse
from pathlib import Path
import cv2
from src.io import load_config,image_files,read_image,write_csv,save_labels
from src.pipeline import predict
from src.morphology import extract_features,FIELDS

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("inputDir")
    parser.add_argument("outputDir")
    args=parser.parse_args()
    cv2.setNumThreads(4)
    config=load_config(Path(__file__).resolve().parent/"configs/baseline_v0.yaml")
    out=Path(args.outputDir); out.mkdir(parents=True,exist_ok=True)
    for path in image_files(args.inputDir):
        labels=predict(read_image(path),config)
        save_labels(out/f"{path.stem}_labels.tif",labels)
        write_csv(out/f"{path.stem}_features.csv",extract_features(labels),FIELDS)
        print(path.name,flush=True)
if __name__=="__main__": main()
