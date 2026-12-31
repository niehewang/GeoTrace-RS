set -eu
export PYTHONPATH=.:src:tools
mkdir -p out/plots
python -B tools/fig_scale.py out/report/methods.csv out/plots/scale.pdf
python -B tools/fig_edits.py out/report/methods.csv out/plots/edits.pdf
python -B tools/fig_reveal.py out/report/routing.csv out/plots/reveal.pdf out/counter/pairs.csv
python -B tools/fig_recovery.py out out/plots/recovery.pdf
python -B tools/fig_shape.py out/benchmark out/plots/shape.pdf
python -B tools/gallery_data.py out/benchmark out/plots/gallery.npz
python -B tools/fig_states.py out/plots/gallery.npz out/plots/states.pdf
