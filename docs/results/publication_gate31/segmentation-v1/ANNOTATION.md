# Independent Bear annotation panel

Use only the 12 original fitting JPEGs listed with exact absolute paths, IDs, byte hashes and 768×1024 dimensions in [the panel](bear-annotation-panel.json). The [unmarked contact sheet](bear-annotation-contact.jpg) identifies the images. Eight are spaced in capture order. Four cover additional candidate truncations. The panel spans frontal, side and back views, reflective tray interiors, narrow handles or limbs, background reflections and frame edges.

1. Open each original JPEG in a local editor such as GIMP, Krita or CVAT. Work at the original dimensions. Load the photo alone. Use a separate annotation session from any prompt work.
2. Mark the full bear-and-tray assembly as foreground. Include reflections on the object, the tray interior, the rim and the visible bear. Exclude the mat, table, backdrop, detached shadows and reflections outside the physical assembly. Retain background holes through the assembly. Stop a truncated part exactly at the frame edge. Ignore any object hidden beyond the frame.
3. Use a hard polygon or brush, with antialiasing and feathering disabled for the final raster. Save one 8-bit single-channel PNG with foreground 255 and background 0, such as `1.png` for ID 1. Export all 12 PNGs together to a fresh annotation folder, plus an optional text note for uncertain boundaries or adjudication.
4. Record annotation operator, date, tool, ambiguous edges and approximate time. Have a second person review the difficult cases if available. Keep this folder separate from model images, prompt files and candidate masks. The scorer accepts exactly the 12 fixed IDs at full resolution. The baseline freeze and its image-only prompts remain fixed before any scoring.

Do not view historical mask contours, predicted logits or scan renders while drawing the evaluation annotations. Targeted corrections use separate image-only interactions on proposed masks. Keep the first-pass predictions and interaction records.
