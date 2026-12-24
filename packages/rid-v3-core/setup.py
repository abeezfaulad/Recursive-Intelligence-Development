from setuptools import Extension, setup

setup(
    ext_modules=[
        Extension(
            "rid_v3._native_cpu",
            ["src/rid_v3/_native_cpu.c"],
            optional=True,
        )
    ]
)
