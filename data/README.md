# Public data preparation

Prepare public data separately. No dataset files are included.
Supply locations in a copy of configs/evaluation.example.json.

| Dataset | Official source | Layout |
|---|---|---|
| TextZoom | https://github.com/JasonBoy1/TextZoom | train1/, train2/, test/easy/, test/medium/, test/hard/ |
| IIIT5k, SVT, IC13, IC15, SVTP, CUTE80 | https://github.com/baudm/parseq#datasets | standard/<name>/ |
| Total-Text | https://github.com/cs-chan/Total-Text-Dataset | Official source images and annotations, plus the exact detector crop manifest |
| ICDAR2015 | https://rrc.cvc.uab.es/?ch=4 | Official source images and annotations, plus the exact detector crop manifest |
| COCO-Text | https://bgshih.github.io/cocotext/ | Labeled training-word LMDB |
| Uber-Text | https://github.com/uber-research/UberText | Labeled training-word LMDB |

Each LMDB directory contains data.mdb and lock.mdb.
TextZoom keys are image_lr-000000001, image_hr-000000001 and label-000000001.
Standard keys are image-000000001 and label-000000001.
Labels use lowercase ASCII letters and digits, length 1–25.
Retained TextZoom counts are 17,237 training pairs and 1,616 / 1,410 / 1,343 test words.
Six benchmark counts are 3,000 / 647 / 1,015 / 2,077 / 645 / 288.

External crop CSV columns are path,image_id,photo_id,label. Paths are relative to the CSV.
Expected counts are 1,206 Total-Text and 1,482 ICDAR2015 matched detector crops.
The 298-word blur subset uses the original cached threshold computed on all 1,780 ICDAR2015 detections, intersected with valid matches.
Ground-truth crops are a different set. Exact detector manifests are supplied under realworld_crops/.

Replay uses labeled training words only. Verify image-hash separation from development, test and appendix pools before use.

## Reconstruct real-world detector crops without distributed images

realworld_crops/totaltext.csv has 1,206 words; ic15.csv has 1,482 words, with exactly 298 flagged in_blur_subset=1.
image_id is the official image filename including its original extension.
detection_polygon is a JSON quadrilateral in source-image pixel coordinates, ordered top-left, top-right, bottom-right, bottom-left.
matched_gt_index is the original 1-based annotation row (ICDAR text line or Total-Text polygt row), before ignored annotations are removed.
IoU and the original word_label are copied from verified saved detection-to-GT matches, without rounding.
Rows follow the saved detector-cache order. Labels are normalized only when scoring.

Supply official images_root and a manifest location in the evaluation configuration.
The evaluation loader directly recreates crops in memory; no intermediate image files are needed.
It uses OpenCV INTER_CUBIC perspective warping with BORDER_REPLICATE.
Width is round(max(top edge,bottom edge)); height is round(max(left edge,right edge)); each is at least 2.
The target corners are (0,0),(w-1,0),(w-1,h-1),(0,h-1).
If unrounded height > 1.5 times unrounded width, rotate 90 degrees counterclockwise.
Total-Text source loading ignores EXIF orientation, matching the original pipeline.
Convert BGR to RGB, then apply PIL bicubic directly to width 128, height 32.

Example evaluation entry

    "Total-Text": {"manifest":"data/realworld_crops/totaltext.csv","images_root":"/path/to/official/TotalText/Images/Test","expected":1206}
    "ICDAR2015": {"manifest":"data/realworld_crops/ic15.csv","images_root":"/path/to/official/ch4_test_images","expected":1482}
    "IC15-blur": {"manifest":"data/realworld_crops/ic15.csv","images_root":"/path/to/official/ch4_test_images","blur_only":true,"expected":298}

Manifests contain no pixels. Duplicate detections remain separate rows, as in the paper evaluation.
