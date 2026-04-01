# 🌱 DCGAN Image Generation Project
## 📌 About the Project
This project is based on a Deep Convolutional Generative Adversarial Network (DCGAN), which is used to generate new images from a given dataset.
The model learns patterns from real images and tries to create similar-looking images using a generator network, while a discriminator network checks whether the images are real or fake.
---
## 🎯 What I Did
* Built a GAN model using Python and TensorFlow/Keras
* Trained the model on a dataset of images
* Generated new synthetic images after training
* Tested the model using an inference script
---
## 🛠️ Technologies Used
* Python
* TensorFlow / Keras
* NumPy
* Matplotlib
---
## ▶️ How to Run the Project
### 1. Install required libraries
pip install -r requirements.txt
### 2. Train the model
python src/train_dcgan.py
### 3. Generate images
python src/inference.py
---
## 📊 Output
After training, the model generates a grid of synthetic images.
The quality of images depends on the dataset size and training time.
---
## 📁 Project Structure
src/           → model, training and inference code  
data/          → dataset  
checkpoints/   → saved models  
## 💡 Note
Currently, the dataset used is small, so the generated images may not be very clear. Increasing the dataset size and training time can improve the results.
---
output
<img width="902" height="947" alt="image" src="https://github.com/user-attachments/assets/37df46f7-ee4a-436a-a6d1-561783fdd0eb" />

## 👩‍💻 Author
Bhavya Juluru
