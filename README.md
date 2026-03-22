# Deep Learning Project (CNN + RNN + GAN)

# About this Project

This project was done as part of a deep learning lab to understand how different neural network models work in practice.

It includes:

* CNN for image classification
* RNN, LSTM, GRU for sequence learning
* GAN for image generation

All models were implemented using PyTorch.

# What I Did

# CNN (Image Classification)

I built a simple Convolutional Neural Network and trained it on the Fashion-MNIST dataset.
The model uses convolution layers, ReLU activation, pooling, batch normalization, and dropout.

I evaluated it using:

* Accuracy
* Confusion matrix
* Training loss graph

# RNN / LSTM / GRU

For sequence learning, I used a time-series dataset (sine wave).

I implemented:

* Basic RNN
* LSTM
* GRU

Then compared them based on:

* Loss values
* Training stability

LSTM performed better overall.

# GAN (Image Generation)

I implemented a basic GAN with:

* Generator
* Discriminator

The model was trained on Fashion-MNIST and generated images over multiple epochs.

I observed:

* Improvement in image quality over time
* Some instability during training (common in GANs)

# Outputs

All results are saved in the `outputs/` folder:

* CNN loss graph
* RNN comparison graph
* GAN generated images

# Requirements

Install the required libraries using:

pip install -r requirements.txt

# How to Run

Run each file separately:

python cnn.py
python rnn.py
python gan.py

---

# Project Structure

DeepLearningProject/
│── cnn.py
│── rnn.py
│── gan.py
│── outputs/
│── README.md
│── requirements.txt


# Notes

* The project was tested in Google Colab and works correctly.


# Conclusion

This project helped me understand:

* How CNNs extract features from images
* Why LSTM/GRU perform better than basic RNN
* How GANs learn to generate data

