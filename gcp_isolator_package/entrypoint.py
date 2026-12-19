"""Dispatch the container to training or trained-model validation visualization."""
import runpy
import sys


if len(sys.argv) > 1 and sys.argv[1] == 'predict-validation':
    sys.argv = ['/app/predict_validation.py', *sys.argv[2:]]
    runpy.run_path('/app/predict_validation.py', run_name='__main__')
elif len(sys.argv) > 1 and sys.argv[1] == 'gate-benchmark':
    sys.argv = ['/app/gate_benchmark.py', *sys.argv[2:]]
    runpy.run_path('/app/gate_benchmark.py', run_name='__main__')
elif len(sys.argv) > 1 and sys.argv[1] == 'train-pole':
    sys.argv = ['/app/train_pole_detector.py', *sys.argv[2:]]
    runpy.run_path('/app/train_pole_detector.py', run_name='__main__')
elif len(sys.argv) > 1 and sys.argv[1] == 'predict-pole-validation':
    sys.argv = ['/app/predict_pole_validation.py', *sys.argv[2:]]
    runpy.run_path('/app/predict_pole_validation.py', run_name='__main__')
elif len(sys.argv) > 1 and sys.argv[1] == 'predict-two-stage-validation':
    sys.argv = ['/app/predict_two_stage_validation.py', *sys.argv[2:]]
    runpy.run_path('/app/predict_two_stage_validation.py', run_name='__main__')
else:
    sys.argv[0] = '/app/train.py'
    runpy.run_path('/app/train.py', run_name='__main__')
