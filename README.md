<h1 align="center">Heartbeat Classifier</h1>
<p align="center"><strong>PyTorch · 1D CNN · MIT-BIH Arrhythmia Database</strong></p>
<p align="center"><a href="https://heartbeat-classifier-web.vercel.app"><b>Explore ECG waveforms ↗</b></a></p>

![ECG explorer with Ventricular selected](https://github.com/user-attachments/assets/b5b0485d-6bfe-447d-94b3-b9b58c23bdba)

Compare four types of heartbeats in the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/). The Python project trains a 1D convolutional network and compares standard training with class weighting.

**Classes** · Normal · Supraventricular · Ventricular · Fusion

Look at recall for each class to see which beats the model misses. The browser visualizer is for education only.

## Explore a heartbeat

Open the visualizer and switch from **Normal** to **Ventricular**. Compare the width and shape of the central spike. Then select **Fusion** to see how the displayed waveform changes.

| Experiment | Question it answers |
| --- | --- |
| Beat segmentation | How do we turn a continuous ECG recording into individual training examples? |
| Baseline CNN | Which classes does the model recognize most reliably? |
| Class-weighted loss | Does giving rare beats more weight improve recall without too many false positives? |

Use the confusion matrix to see which classes the model mixes up. Read precision alongside recall, especially when one class dominates the dataset.

> **Research use only** · The examples illustrate a signal classification task and cannot diagnose a heart condition.

## Run locally

```sh
python -m pip install -r requirements.txt
python -m heartbeat_classifier.data --download
python -m heartbeat_classifier.train --epochs 20
```

[Detailed setup and technical notes](https://github.com/xt67/Heartbeat-Classifier/blob/0e54136a1c66eb73dad38cdce7d92ce29afdd8cc/README.md)

