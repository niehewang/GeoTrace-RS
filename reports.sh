set -eu
export PYTHONPATH=.:src:tools
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B tools/panel_report.py out/benchmark out/report --require-complete
for d in LandCover Mass DeepEarthMY LoveDA
do
    python -B tools/mechanism_report.py build out/benchmark "out/mech_$d" --datasets "$d"
done
python -B tools/mechanism_report.py merge out/mechanism out/mech_LandCover out/mech_Mass out/mech_DeepEarthMY out/mech_LoveDA
python -B tools/counterfactual.py out/benchmark out/counter --require-complete
python -B tools/audit_hagen.py out/benchmark out/hagen out/hagen_audit --workers 6
python -B tools/align_guard.py --self-test
python -B replay.py align
