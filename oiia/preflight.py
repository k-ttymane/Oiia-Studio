"""Installation checks, never open a window or render sample audio."""
import argparse
import shutil
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cuda', action='store_true')
    args = parser.parse_args()
    try:
        import numpy
        import scipy
        import soundfile
        import mido
        import tkinter
        from PIL import Image, ImageTk
        for name in ('ffmpeg', 'ffplay'):
            if not shutil.which(name):
                raise RuntimeError(f'{name} missing from PATH; install FFmpeg and reopen terminal')
        print(f'Core dependencies OK ({sys.executable})', flush=True)
        if args.cuda:
            import torch
            import torchvision
            import torchaudio
            import torchcrepe
            import onnx
            import onnxruntime as ort
            from audio_separator.separator import Separator
            if not torch.cuda.is_available() or not str(torch.version.cuda).startswith('12.'):
                raise RuntimeError('Expected CUDA 12.x PyTorch and an accessible NVIDIA GPU')
            print(f'Torch {torch.__version__}; CUDA {torch.version.cuda}; {torch.cuda.get_device_name(0)}')
            print(f'GPU tensor test: {torch.ones(2, device="cuda").sum().item()}')
            if ort.__version__ != '1.22.0':
                raise RuntimeError(f'Expected ONNX Runtime 1.22.0, found {ort.__version__}')
            ort.preload_dlls()
            # Exercise the native CUDA provider, not merely the advertised provider list.
            from onnx import helper, TensorProto
            inputs = [helper.make_tensor_value_info('x', TensorProto.FLOAT, [2]),
                      helper.make_tensor_value_info('y', TensorProto.FLOAT, [2])]
            graph = helper.make_graph([helper.make_node('Add', ['x', 'y'], ['z'])], 'cuda_check', inputs,
                                      [helper.make_tensor_value_info('z', TensorProto.FLOAT, [2])])
            model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid('', 17)])
            options = ort.SessionOptions()
            options.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
            session = ort.InferenceSession(model.SerializeToString(), sess_options=options,
                                           providers=['CUDAExecutionProvider'])
            if 'CUDAExecutionProvider' not in session.get_providers():
                raise RuntimeError('ONNX Runtime failed to initialize CUDA provider')
            result = session.run(None, {'x': numpy.ones(2, numpy.float32), 'y': numpy.ones(2, numpy.float32)})[0]
            if not numpy.allclose(result, 2):
                raise RuntimeError('ONNX CUDA test gave an unexpected result')
            print('ONNX Runtime CUDA test passed.')
        return 0
    except Exception as exc:
        print(f'Preflight failed: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
