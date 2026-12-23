# MuJoCo upgrade verification

Updated myenv (Python 3.11) and environment.yml from 3.9.0 to 4.2.0. The initial upgrade removed shared bindings. Reinstalling mujoco, mujoco-core and mujoco-studio together at 4.2.0 with --force-reinstall --no-deps restored them.

Run in myenv from the project root.

```powershell
python -c "import mujoco as m, mujoco.viewer; print(m.__version__); model=m.MjModel.from_xml_path('HemisAcoustic/assets/mujoco_levitator.xml'); data=m.MjData(model); m.mj_step(model,data); print(data.time); assert data.time==model.opt.timestep"
python -m unittest discover -s tests
python -m pip check
```

Model loading and one timestep passed at 0.0001 s. All six tests passed. Interactive viewer playback remains unverified. The broader dependency check failed on missing nest-asyncio, psutil and tornado for IPython and Jupyter.
