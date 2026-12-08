# HDF5 to video

FLASH simulation output of an exploding white dwarf (a Type Ia supernova) -> interactive 3D viewers -> a 4K movie.
All screenshots below are real outputs of one data file (plot file 191, t = 0.420 s).

![Movie frame](docs/screenshots/movie_frame.png)

## 1. `reduce_all.py`: reduce the plot files
Reads the FLASH HDF5 plot files and keeps only the leaf blocks inside the star.
Writes temp, dens, lrat, pres, vort and vmag as compact 16-bit log10 files, one per field.

![reduce_all.py output](docs/screenshots/reduce_all.png)

## 2. `make_html.py`: one 3D viewer per file
Builds a self-contained HTML page per file, ray-traced live on the GPU from the raw AMR cells.
Temperature and density layers and lrat strands; colors, layers and camera can be changed in the page.

![make_html.py viewer](docs/screenshots/make_html_viewer.png)

It also writes each file's flame surface, which the camera editor shows:

![make_html.py flame layer](docs/screenshots/make_html_flame_layer.png)

## 3. `camera_editor.html`: plan the camera
Shows the camera path over the whole run, with the flame of the file on screen.
Set keyframes and timing, then save `camera_path.json`.

![Camera editor](docs/screenshots/camera_editor.png)

## 4. `make_inbetween.py`: smooth slow motion
Interpolates extra data states between two files where the camera path needs more frames.
Needs at least two files, so it has no screenshot here (one file was run).

## 5. `make_ready.py`: GPU-ready data
Packs each viewer's cells into GPU textures, so the movie renderer loads them in seconds.

![make_ready.py output](docs/screenshots/make_ready.png)

## 6. `make_storyboard.py`: the movie
Renders every frame in headless Chrome, adds colorbars, time, distance bar and subtitles, and joins the frames with ffmpeg.
The frame at the top is one of its outputs (720p, rendered without a GPU).

## Run
```
mpirun -n <num> python3 reduce_all.py                                # next to the plot files
mpirun -n <num> python3 make_html.py settings.json                   # the rest in reduced_dens/plot/
mpirun -n <num> python3 make_inbetween.py settings.json
mpirun -n <num> python3 make_ready.py
mpirun -n <num> python3 make_storyboard.py storyboard.json 2160p
```
Every script, option and output: [docs/REFERENCE.md](docs/REFERENCE.md).
