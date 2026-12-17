<div align="center">
  
# EFSP: An Error-Feedback-Enhanced Streaming Prediction Framework with Memory Correction and Trajectory Refinement
</div>

<p align="center">
  <strong>Renhuan Ji, Shaohua Cui, Feng Rui, Yuxiang Liao, Baozhen Yao, Junjie Zhang</strong>
</p>

## 📝 Abstract
<p align="justify">
Accurate prediction of surrounding agents' motion is essential for safe autonomous driving. However, in streaming trajectory prediction, the historical memory formed by the previous round's features and prediction results contains uncorrected errors. These errors will propagate to subsequent rounds and degrade prediction performance. To address this issue, this paper proposes Error-Feedback-Enhanced Streaming Prediction (EFSP), a prediction framework that couples memory correction with trajectory refinement to establish a prediction--observation--correction loop. First, an error-feedback-based memory correction method is proposed by introducing a gated recurrent unit (GRU) error encoder and a gated correction module. Specifically, the trajectories predicted in the previous round are aligned with new observations in space and time, the pointwise position errors at overlapping timestamps are computed and encoded by the GRU error encoder, and the corresponding historical memory is corrected by the gated correction module using the encoded errors. Second, a trajectory refinement method is proposed by introducing cross-round attention and a coordinate residual head. Cross-round attention fuses the corrected historical features with the current prediction features, and the coordinate residual head regresses pointwise residuals from the fused features to refine the coarse trajectories. The performance of EFSP is evaluated on the Argoverse 2 validation set for both single-agent prediction and multi-agent joint prediction tasks. In single-agent prediction tasks, compared to DeMo, EFSP reduces minADE<sub>6</sub> and minFDE<sub>6</sub> by 10.83% and 8.20% respectively. Its miss rate is also reduced from 15.2% to 13.0%. In multi-agent joint prediction tasks, EFSP achieves an avgMinADE<sub>6</sub> of 0.55 m, which is the lowest among the compared methods. 
</p>



## 🎞️ Pipeline
<div align="center">
  <img src="assets/main.png"/>
</div><br/>


## 🛠️ Get started

### Create and Activate Virtual Environment
```
conda create -n SFSP python=3.11
conda activate SFSP
```

<!-- ```
conda deactivate #Deactivate the current environment
conda env remove --name SFSP  # Remove the SFSP environment
conda env list   #Verify that the SFSP environment was removed
``` -->

### Install PyTorch
We tested our implementation with torch 2.8.0 and CUDA 12.8

Install PyTorch e.g.
```
pip install torch==2.8.0 torchvision --index-url https://download.pytorch.org/whl/cu128
```
<!-- pip show torch #Show the installed PyTorch version -->

### Install Dependencies
```
pip install -r ./requirements.txt
```


### Install Mamba
we follow the settings outlined in [VideoMamba](https://github.com/OpenGVLab/VideoMamba).

```
cd third_party/causal-conv1d
conda install -c "nvidia/label/cuda-12.8.0" cuda-toolkit=12.8 --force-reinstall
pip install . --no-build-isolation
cd third_party/mamba
pip install . --no-build-isolation
```



## ⚙️ Dataset Setup

### Download the [Argoverse 2 Motion Forecasting Dataset](https://www.argoverse.org/av2.html)

<!-- 
### Download the [Argoverse 1 Motion Forecasting Dataset](https://www.argoverse.org/av1.html#forecasting-link)

### nuScenes
Please follow the [official guidelines.](https://www.nuscenes.org/nuscenes#download) -->

Store the Argoverse 2 Motion Forecasting dataset outside the SFSP repository.
If you store the Argoverse 2 (AV2) dataset at `~/data/Argoverse2`, its directory structure  be:

```
~/data/Argoverse2
├── train
│   ├── 0000b0f9-99f9-4a1f-a231-5be9e4c523f7
│   ├── 0000b6ab-e100-4f6b-aee8-b520b57c0530
│   └── ...
├── val
│   ├── 00010486-9a07-48ae-b493-cf4545855937
│   ├── 00062a32-8d6d-4449-9948-6fedac67bfcd
│   └── ...
├── test
│   ├── 0000b329-f890-4c2b-93f2-7e2413d4ca5b
│   ├── 0008c251-e9b0-4708-b762-b15cb6effc27
│   └── ...
```
<!-- ├── av2_mf_focal_test_annotations.parquet
└──av2_mf_multi_test_annotations.parquet -->



### Data Preprocessing

Preprocess the **Argoverse 2** dataset by running:

```
python preprocess_av.py --data_root=~/data/Argoverse2 -p
```

If preprocessing fails with an error involving `np.bool`, open the
`av2/utils/typing.py` file shown in the traceback. In the `SFSP` Conda
environment with Python 3.11, the file may be located at:

```text
~/anaconda3/envs/SFSP/lib/python3.11/site-packages/av2/utils/typing.py
```

Find the `NDArrayBool` definition (around line 15) and replace `np.bool`
with `np.bool_`:

```python
NDArrayBool = npt.NDArray[np.bool_]
```

Save the file and rerun the preprocessing command.



<!-- Preprocess the **Argoverse 1** dataset by executing
```
python preprocess_av.py --data_root=/path/to/av1_data_root -p --av1
```

For nuScenes please run the standalone [`nus_extractor.py`](https://github.com/a-pru/sharp/blob/main/src/datamodules/nus_extractor.py) script in the `src/datamodules` folder. -->


After preprocessing, SFSP loads the processed dataset directly from the absolute path specified in the configuration. Keeping the dataset outside the repository allows you to back up the project without copying the dataset each time.


### The structure of the dataset after processing
```
~/data/Argoverse2
└── SFSP_processed
    ├── train
    ├── val
    └── test
```



## 🚗 Training on Single-Agent Benchmarks
Train SFSP model on single-agent data using

```
python train.py --config-name=config datamodule.pl_module.data_root=~/data/Argoverse2/SFSP_processed/
```
Select the data root for the corresponding dataset.  

## 📊 Evaluation on Single-Agent Benchmarks
Evaluate SFSP model using
```
python eval.py --config-name=config datamodule.pl_module.data_root=~/data/Argoverse2/SFSP_processed/ checkpoint=/path/to/checkpoint.ckpt
```
Select the data root for the corresponding dataset. 

**AV2 Single-Agent Checkpoint provided in the repository.**
```
python eval.py --config-name=config datamodule.pl_module.data_root=~/data/Argoverse2/SFSP_processed/ checkpoint=exps/av2_single_agent/epoch_58-minFDE6_1.1636806726455688.ckpt
```

Expected results:
| MR<sub>6</sub>  | b-minFDE<sub>6</sub>  | minADE<sub>1</sub> | minADE<sub>6</sub>  | minFDE<sub>1</sub> | minFDE<sub>6</sub> |
| :---            | :---                  | :---               | :---                | :---               | :---               |
| 0.130           | 1.830                 | 1.480              | 0.601               | 3.721              | 1.164              | 

## 🎬 AV2 Single-Agent Visualization
Visualize the prediction results using
```
python visualize_av2_sa.py --checkpoint=/path/to/checkpoint.ckpt --scenario-index=77 --output=outputs/SFSP-av2/scene.mp4 --image-output=outputs/SFSP-av2/scene.png --duration=11 --fps=10 --dpi=150
```


| Argument | Description |
| --- | --- |
| `--checkpoint` | Path to the trained model checkpoint. |
| `--scenario-index` | Index of the AV2 scenario to visualize. Change `77` to select another scenario. |
| `--output` | Path to the output MP4 video. |
| `--image-output` | Path to the output PNG image. |
| `--duration` | Video duration in seconds. |
| `--fps` | Video frame rate in frames per second. |
| `--dpi` | Rendering resolution in dots per inch. |




## 🚗🚙 Training and Evaluation on AV2 Multi-Agent Benchmark

Initialize the Multi-Agent Model from a Single-Agent Checkpoint

Before training the multi-agent model, set `pretrained_single_agent` in
`SFSP_ma.yaml` to the path of your trained single-agent checkpoint.
The multi-agent model uses this checkpoint to initialize the forecasting
backbone shared across focal agents.

```
pretrained_single_agent: /path/to/single_agent_checkpoint.ckpt
```


Train SFSP model for multi-agent trajectory prediction:
```
python train.py --config-name=config_ma datamodule.pl_module.data_root=~/data/Argoverse2/SFSP_processed/
```

## 📊 Evaluation on AV2 Multi-Agent Benchmark

Evaluate SFSP model using
```
python eval.py --config-name=config_ma datamodule.pl_module.data_root=~/data/Argoverse2/SFSP_processed/ checkpoint=/path/to/checkpoint.ckpt
```
**AV2 Multi-Agent Checkpoint provided in the repository.**
```
python eval.py --config-name=config_ma datamodule.pl_module.data_root=~/data/Argoverse2/SFSP_processed/ checkpoint=exps/av2_multi_agent/epoch_25-AvgMinFDE_1.1915645599365234.ckpt
```
Expected results:

| actorMR<sub>6</sub>| avgBrierMinFDE<sub>6</sub> | avgMinADE<sub>1</sub> | avgMinADE<sub>6</sub>   | avgMinFDE<sub>1</sub>  | avgMinFDE<sub>6</sub>  | 
| ---:               | ---:                       | ---:                  | ---:                    | ---:                   | ---:                   |
| 0.16               | 1.83                       | 1.01                  | 0.55                    | 2.53                   | 1.18                   | 


## 🎬 AV2 Single-Agent Visualization
Visualize the prediction results using
```
python visualize_av2_ma.py --checkpoint=/path/to/checkpoint.ckpt --scenario-index=77 --output=outputs/SFSP-av2/scene.mp4 --image-output=outputs/SFSP-av2/scene.png --duration=11 --fps=10 --dpi=150
```

## 📈 Monitor Training with TensorBoard

From the repository root, activate the training environment and launch TensorBoard:

```
conda activate SFSP
tensorboard --logdir outputs/SFSP-av2/lightning_logs
```

Open [http://localhost:6006](http://localhost:6006) in your browser to view the
logged training loss and validation metrics. 
If your experiment uses a different output directory, set `--logdir` to that
experiment's `lightning_logs` directory.




<!-- ## Bibtex
```bibtex
@article{Renhuan2027SFSP,
  title={EFSP: An Error-Feedback-Enhanced Streaming Prediction Framework with Memory Correction and Trajectory Refinement},
  author={Renhuan Ji, Shaohua Cui, Feng Rui, Yuxiang Liao, Baozhen Yao, Junjie Zhang},
  journal={ },
  volume={ },
  number={},
  pages={ },
  year={ },
  publisher = { },
}
``` -->

## Acknowledgements
This repository is based on [DeMo](https://github.com/fudan-zvg/DeMo), [RealMotion](https://github.com/fudan-zvg/RealMotion/), and [Sharp](https://github.com/a-pru/sharp). We thank them for their work!
