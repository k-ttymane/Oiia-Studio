"""Private runtime subprocess protocol; numeric arrays only, no pickle IPC."""
import json
import os
from pathlib import Path
import sys

# The standalone interpreter uses an isolated _pth file, so explicitly add the
# installed application directory (not the current working directory).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ['OIIA_AI_WORKER'] = '1'


def check_package_presence():
    from importlib.util import find_spec
    names=('torch','torchvision','torchaudio','torchcrepe','whisper','audio_separator','onnxruntime','onnx','numpy','scipy','soundfile','mido','PIL')
    missing=[name for name in names if find_spec(name) is None]
    if missing:
        raise RuntimeError('AI packages missing: '+', '.join(missing)+'. Open AI Runtime and install or repair managed GPU/CPU AI. Python is bundled; no Python picker is needed.')


def verify_external(toolkit, ver):
    """Exercise existing packages without installing or fetching model weights."""
    from importlib.metadata import version, PackageNotFoundError
    import numpy as np
    import torch, torchvision, torchaudio, torchcrepe, whisper
    from audio_separator.separator import Separator
    import onnxruntime as ort
    from onnx import helper, TensorProto
    import scipy, soundfile, mido
    from PIL import Image
    from oiia.runtime import AI
    # Keep the model adapter and CREPE API on versions used by the application.
    for pin in AI[:2]:
        name, expected = pin.split('==')
        if version(name) != expected:
            raise RuntimeError(f'{name}: expected {expected}, found {version(name)}')
    try: version('onnxruntime')
    except PackageNotFoundError: pass
    else: raise RuntimeError('CPU ONNX Runtime is installed; select an environment containing only onnxruntime-gpu.')
    version('onnxruntime-gpu')
    if not torch.cuda.is_available(): raise RuntimeError('Existing Torch cannot access CUDA.')
    if toolkit:
        from oiia import system_cuda
        system_cuda.check_version(ver, torch.version.cuda)
    print(f'Torch {torch.__version__}; CUDA {torch.version.cuda}; {torch.cuda.get_device_name(0)}; ONNX {ort.__version__}',flush=True)
    with torch.inference_mode():
        x=torch.ones((16,16),device='cuda')
        if not torch.allclose(x@x,torch.full_like(x,16)): raise RuntimeError('CUDA matrix multiplication failed.')
        conv=torch.nn.functional.conv1d(torch.ones((1,1,32),device='cuda'),torch.ones((1,1,3),device='cuda'))
        if not torch.allclose(conv,torch.full_like(conv,3)): raise RuntimeError('CUDA convolution failed.')
        t=torch.arange(3200,dtype=torch.float32)/16000
        f=torchcrepe.predict(torch.sin(2*torch.pi*220*t)[None,:],16000,160,50,1200,model='full',batch_size=32,device='cuda',pad=True)
        if not torch.isfinite(f).all() or abs(float(f.median())-220)>25: raise RuntimeError('CREPE inference verification failed.')
    inputs=[helper.make_tensor_value_info('x',TensorProto.FLOAT,[16,16])]
    graph=helper.make_graph([helper.make_node('MatMul',['x','x'],['z'])],'gpu_check',inputs,[helper.make_tensor_value_info('z',TensorProto.FLOAT,[16,16])])
    model=helper.make_model(graph,ir_version=10,opset_imports=[helper.make_opsetid('',17)])
    options=ort.SessionOptions(); options.add_session_config_entry('session.disable_cpu_ep_fallback','1')
    session=ort.InferenceSession(model.SerializeToString(),sess_options=options,providers=['CUDAExecutionProvider'])
    if 'CUDAExecutionProvider' not in session.get_providers(): raise RuntimeError('ONNX CUDA initialization failed; no CPU fallback permitted.')
    if not np.allclose(session.run(None,{'x':np.ones((16,16),np.float32)})[0],16): raise RuntimeError('ONNX CUDA inference failed.')
    if toolkit:
        system_cuda.audit(toolkit,ver,require_blas=True)
    print('Existing GPU runtime verified. No packages installed.',flush=True)


def main():
    argv = sys.argv[1:]
    toolkit = None
    if argv and argv[0] == '--system-toolkit':
        toolkit = argv[1]; argv = argv[2:]
    task, *args = argv
    if task in ('verify','verify-external'):
        check_package_presence()
    if task == 'verify-external':
        toolkit = args[0] or None
    if toolkit:
        from oiia import system_cuda
        ver = system_cuda.prepare(toolkit)
    if toolkit and task != 'verify-external':
        import torch
        system_cuda.check_version(ver, torch.version.cuda)
        if not torch.cuda.is_available(): raise RuntimeError('System CUDA is no longer accessible; reverify in AI Runtime.')
    if task == 'verify-external':
        verify_external(toolkit, ver if toolkit else None)
        return
    if task == 'verify':
        mode, = args
        from oiia.runtime import TORCH, AI, ORT
        from importlib.metadata import version, PackageNotFoundError
        import numpy as np
        import torch, torchvision, torchaudio, torchcrepe, whisper
        from audio_separator.separator import Separator
        import onnxruntime as ort
        backend = 'cu128' if mode == 'cuda' else 'cpu'
        for pin in (*TORCH, *AI, ORT[mode]):
            name, expected = pin.split('==')
            if name in ('torch','torchvision','torchaudio'): expected += '+' + backend
            if version(name) != expected:
                raise RuntimeError(f'{name}: expected {expected}, found {version(name)}')
        other_ort = 'onnxruntime' if mode == 'cuda' else 'onnxruntime-gpu'
        try: version(other_ort)
        except PackageNotFoundError: pass
        else: raise RuntimeError('Both ONNX Runtime distributions are installed; repair required.')
        if mode == 'cuda':
            from oiia.preflight import main as preflight
            sys.argv = [sys.argv[0], '--cuda']
            if preflight(): raise RuntimeError('CUDA verification failed.')
        elif torch.version.cuda is not None:
            raise RuntimeError('CPU runtime unexpectedly includes CUDA Torch.')
        else:
            if torch.ones(2).sum().item() != 2: raise RuntimeError('CPU tensor test failed.')
            from onnx import helper, TensorProto
            x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [2])
            z = helper.make_tensor_value_info('z', TensorProto.FLOAT, [2])
            graph = helper.make_graph([helper.make_node('Add', ['x','x'], ['z'])], 'cpu_check', [x], [z])
            model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid('',17)])
            session = ort.InferenceSession(model.SerializeToString(), providers=['CPUExecutionProvider'])
            if not np.allclose(session.run(None, {'x':np.ones(2,np.float32)})[0], 2):
                raise RuntimeError('ONNX CPU verification failed.')
        with torch.inference_mode():
            t = torch.arange(3200, dtype=torch.float32) / 16000
            f = torchcrepe.predict(torch.sin(2*torch.pi*220*t)[None,:],16000,160,50,1200,
                                    model='full',batch_size=32,device=mode,pad=True)
            if not torch.isfinite(f).all() or abs(float(f.median())-220)>25:
                raise RuntimeError('CREPE inference verification failed.')
        print('Runtime verification passed (Torch, ONNX, CREPE, separator and Whisper imports).', flush=True)
    elif task == 'separate':
        from oiia.separation import worker
        worker(*args)
    elif task == 'pitch':
        import numpy as np
        from oiia.neural import track
        source, dest, gate, device = args
        results = track(np.load(source, allow_pickle=False), float(gate), 'crepe', device, lambda s: print(s,flush=True))
        np.savez(dest, **dict(zip(('y','pitch','rms','quality'), results)))
    elif task == 'words':
        import numpy as np
        from oiia.words import word_spans
        source,dest,device = args
        spans = word_spans(np.load(source, allow_pickle=False),device,lambda s: print(s,flush=True))
        Path(dest).write_text(json.dumps(spans),encoding='utf-8')
    else:
        raise ValueError(f'Unknown AI task: {task}')
    if toolkit:
        system_cuda.audit(toolkit, ver)


if __name__ == '__main__':
    main()
