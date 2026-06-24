import {
  SelfieSegmentation
} from "@mediapipe/selfie_segmentation";

let segmenter = null;

export async function initSegmentation() {

  if (segmenter) return segmenter;

  segmenter =
    new SelfieSegmentation({
      locateFile: (file) =>
        `https://cdn.jsdelivr.net/npm/@mediapipe/selfie_segmentation/${file}`
    });

  segmenter.setOptions({
    modelSelection: 1
  });

  return segmenter;
}