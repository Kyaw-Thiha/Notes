# Camera Model & Calibration
## Pinhole Camera Model
Pinhole camera model simplifies the projection of a 3D world onto a 2D image plane using geometric relationships.

![image|600](https://notes-media.kthiha.com/Camera-Model/7125250f56fa3dc887873b47c2a3d7f7.png)

Each 3D point in the scene is projected through the pinhole to a corresponding
point on the image plane.

---
### Complete Pinhole Model
![image|700](https://notes-media.kthiha.com/Camera-Model/b0a9e9d06de61a6f2a2e76ad183b5612.png)

---
### Perspective Projection
![image|500](https://notes-media.kthiha.com/Camera-Model/ea14ff637ee1e8f486b52ba54af1edb3.png)

---
### Image to Pixels
![image|600](https://notes-media.kthiha.com/Camera-Model/637e6b4eeecdd7f74c25104658f9b376.png)

---
## Camera Calibration
![image|700](https://notes-media.kthiha.com/Camera-Model/c6c7e77f61eede9676d66ce7b6901806.png)

---
### Evaluating Camera Calibration
We use the reprojection error defined as
$$
e_{i} = p_{i}^{observed} - p_{i}^{projected}
$$
and compute the root mean-squared error
$$
RMSE = \sqrt{ \frac{1}{N} \sum^{N}_{i=1} ||e_{i}||  }
$$

---
