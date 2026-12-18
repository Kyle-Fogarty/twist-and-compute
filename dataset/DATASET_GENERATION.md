# Dataset generation

## Overview

The dataset has 150 object-centric RGB photographs in three classes: car, airplane, and chair, with 50 images per class. Each image shows exactly one object of its class, centered in the frame. All images are real photographs; drawings, paintings, renders, and diagrams are excluded.

## Source

Images were collected from [Wikimedia Commons](https://commons.wikimedia.org) through the MediaWiki API using a custom Python script. Candidates were found with CirrusSearch full-text queries over the file namespace:

- **Cars and airplanes.** Queries combined Wikidata structured-data statements with filename terms. The statements were *depicts* automobile (`haswbstatement:P180=Q1420`) or *depicts* airplane (`P180=Q197`). The filename terms covered body styles (e.g. *sedan*, *convertible*), manufacturers (e.g. *Toyota*, *Boeing*, *Cessna*), and models (e.g. *A320*, *737*).
- **Chairs.** Queries used filename terms for chair types, e.g. *side chair*, *armchair*, *rocking chair*, *Windsor chair*, and *office chair*. Several queries targeted museum collection photographs, e.g. from the Metropolitan Museum of Art.

There were 26–34 queries per class. To keep the classes diverse, at most 10 candidates were taken from any single query, and the final images were picked round-robin across queries. Filenames containing terms that point to non-photographic or off-target content were discarded before download. Examples of such terms are *drawing*, *diagram*, *engine*, *interior*, *toy*, *model*, and *painting*.

Every image is freely licensed: CC0, public domain, CC BY, or CC BY-SA. The author, license, and source URL of each file are recorded in `metadata.csv`.

## Automatic filtering

Each downloaded candidate (about 1280 px wide) was passed through a YOLO11-L object detector (Ultralytics, pretrained on COCO). COCO already includes the classes *car*, *airplane*, and *chair*. A candidate was accepted only if it met all of these criteria:

1. **Target present.** The detector found the target class with high confidence: at least 0.60 for cars and airplanes, and at least 0.45 for chairs.
2. **Large enough.** The object's bounding box covered at least 10% of the image.
3. **Fully in frame.** The bounding box did not touch the image border.
4. **No competing objects.** No other instance of the class, and no related object such as another vehicle, couch, or table, covered more than 3% of the main object's box area.
5. **No people.** No person covered more than 1.5% of the image.
6. **Not monochrome.** The mean saturation inside the object box was at least 0.07. This rejects black-and-white photographs and line drawings.

Accepted images were cropped symmetrically around the detected box with a margin of about 18%. The crop was widened toward a 3:2 aspect ratio where the image allowed, so the object sits in the center. Crops were then resized to a maximum side of 640 px and saved as JPEG.

## Visual verification

The detector-accepted images were rendered as labelled contact sheets. A vision-language model (VLM), the multimodal AI assistant used to build the dataset, inspected the sheets. Images were rejected if they showed any of the following:

- Background objects of the same class that the detector missed.
- Open hoods or doors.
- People or vehicles in the scene.
- Paintings or watercolor renderings, which the detector accepts as real chairs.
- Near-duplicates, i.e. several photographs of the same physical object.

Rejected candidates were replaced from the remaining pool. The final images were then re-inspected. Per-image verification notes are in `REVIEW.md`, and rejected candidates with reasons are listed in `veto.txt`.

| Class | Candidates evaluated by detector | Passed detector | Rejected in visual review | Final |
| --- | --- | --- | --- | --- |
| Cars | 370 | 90 | 23 | 50 |
| Airplanes | 191 | 75 | 7 | 50 |
| Chairs | 477 | 97 | 31 | 50 |

Exact duplicates were removed by SHA-256 hash. All 150 final files are unique.

## Known biases

- **Chairs.** Most chair images are museum catalogue photographs of 18th–19th century furniture on plain studio backgrounds. Modern and outdoor chairs are under-represented.
- **Airplanes.** The airplane class is mostly commercial airliners, photographed in flight or on the runway, with fewer light aircraft.
- **Cars.** Cars are mostly street-parked passenger vehicles and classic cars at shows, seen from front, side, or three-quarter views.
