<h1 align="center">Heartbeat Classifier</h1>
<p align="center"><a href="https://heartbeat-classifier-web.vercel.app"><b>Explore ECG waveforms ↗</b></a></p>

![ECG explorer with Ventricular selected](https://github.com/user-attachments/assets/b5b0485d-6bfe-447d-94b3-b9b58c23bdba)

Compare four types of heartbeats in the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/). The Python project trains a 1D convolutional network and compares standard training with class weighting.

**Classes** · Normal · Supraventricular · Ventricular · Fusion

Look at recall for each class to see which beats the model misses. The browser visualizer is for education only.

### Run locally

```sh
python -m pip install -r requirements.txt
python -m heartbeat_classifier.data --download
python -m heartbeat_classifier.train --epochs 20
```


[Detailed setup and technical notes](https://github.com/xt67/Heartbeat-Classifier/blob/0e54136a1c66eb73dad38cdce7d92ce29afdd8cc/README.md)
