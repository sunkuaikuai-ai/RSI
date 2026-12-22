from pathlib import Path
from torch.utils.hipify import hipify_python

project = Path('/repo')
source = project / 'csrc/gfx93/decode/sparse_fp8/instantiations/model1_persistent_h64.cu'
hipify_python.hipify(
    project_directory=str(project), output_directory=str(project),
    header_include_dirs=[str(project / x) for x in ('csrc', 'csrc/kerutils/include', 'csrc/gfx93', 'csrc/cutlass/cutlass_3.2.1/include')],
    includes=['/repo/*'], extra_files=[str(source)], show_detailed=False,
    is_pytorch_extension=True, hipify_extra_files_only=True,
)
