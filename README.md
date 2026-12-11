# goldstone-modes-for-deep-information-propagation

This is a code study of the paper [Spontaneous symmetry breaking and Goldstone modes for deep information propagation](https://arxiv.org/abs/2605.14685).

The project consists of two numerical experiments, both focusing exclusively on the **U(1) symmetry case**. The O(N) generalization discussed in the paper is not considered here.

## Theoretical background

The central idea of the paper is that spontaneous symmetry breaking (SSB) can provide a mechanism for information propagation through very deep neural networks. In a neural network, the activation function introduces nonlinearity into the transformations between layers. The paper considers the radial tanh activation $\phi(z)=\frac{\tanh(|z|)}{|z|}z$, which rescales the magnitude of a complex-valued activation while preserving its phase. Consequently, it is equivariant under a global U(1) phase rotation: $\phi(e^{i\alpha}z)=e^{i\alpha}\phi(z)$. The internal linear layers are also constructed to preserve this symmetry. In the complex representation, the network's layer-to-layer dynamics are described by $z^{l+1}=W^l\phi(z^l)$, where $W^l$ is a randomly initialized complex-valued weight matrix.

An interesting aspect of the paper is its interpretation of the layer index as a discrete time coordinate. The propagation of activations through the network can then be described with field theoretical methods, where the transition probabilities between consecutive layers are determined by the randomly initialized weights. Using a path-integral formulation (Appendix C.1), the authors derive the dynamics of the system and identify a phase transition between a symmetry-unbroken and a spontaneously broken phase.

The transition is controlled by the weight initialization scale $\sigma_W$, with the critical value $\sigma_W=1$. Below this value, activations decay towards zero as the network becomes deeper. Above it, the activations approach a nonzero value. In the latter phase, the global phase of the input is preserved through the network, providing a channel for information propagation that can be understood in terms of Goldstone modes. The goal of this code study is to look into this phenomenon from a computational point of view. The SSB should be present in the untrained network, hence this is analyzed in the first numerical demonstration. In the second part, the beneficial effect of the signal propagation on image classification is studied, i.e., this section attempts to reconstruct **Figure 3** of the paper.

## 1. Information propagation and spontaneous symmetry breaking without training

The first test investigates the emergence of the symmetry-breaking transition in an untrained network. A simple complex-valued feedforward network is implemented in PyTorch. Its architecture consists of repeated complex linear transformations followed by the radial tanh activation: $z^{l+1}=W^l\phi(z^l)$.

The network has 64 complex-valued features and 50 layers. Its weights are randomly initialized according to a Gaussian distribution, with the initialization scale varied between experiments. For each value of $\sigma_W$, a random input vector is propagated through the network. The order parameter is then measured at every layer:

$$
c^l=\frac{1}{N}\sum_{j=1}^{N}|\phi(z_j^l)|^2.
$$

The resulting plot shows the evolution of the order parameter as a function of network depth (layer index). Two distinct behaviors can be observed:

- **Symmetry-unbroken phase ($\sigma_W<1$):** The order parameter decays towards zero, indicating that the activations collapse as the network becomes deeper.
- **Symmetry-broken phase ($\sigma_W>1$):** The order parameter remains nonzero, indicating that the network sustains its activation magnitudes across depth.

This experiment is particularly interesting because no training takes place. The transition is already present in the randomly initialized network. It illustrates that the information-propagation mechanism discussed in the paper is an intrinsic property of the network dynamics and its symmetry structure, rather than something that needs to be learned through optimization.

The experiment is intended as a simple qualitative demonstration. Unlike the ensemble-averaged order parameter in the paper, this implementation uses a single randomly initialized network and a single random input for each initialization scale. Consequently, the results are subject to fluctuations arising from the particular random realization and are not averaged over multiple independent networks and inputs.

## 2. Classification and a partial reproduction of Figure 3

The second experiment investigates whether the symmetry structure that enables information propagation also affects the trainability of deep neural networks. For this purpose, the FashionMNIST dataset is used. It consists of grayscale images of size $28\times28$, which are classified into ten different clothing categories. The classifier has three main components:

1. **Input projection:** A standard linear layer maps the flattened 784-dimensional image into a 64-dimensional feature representation.
2. **Internal block:** A stack of 100 hidden layers, each consisting of a linear transformation followed by the radial tanh activation.
3. **Output projection:** A standard linear layer maps the final representation to ten output logits, one for each class.

The internal layers are implemented in two different ways:

- **U(1)-equivariant model:** The linear transformations are constrained to preserve U(1) equivariance. The features are represented as pairs of real numbers, and the linear weights have the corresponding block structure. No biases are used in the internal layers.
- **Generic (non-equivariant) model:** The structured linear transformations are replaced by ordinary fully connected linear layers, while retaining the same radial tanh activation.

This comparison isolates the effect of the equivariant linear transformations while keeping the nonlinear activation unchanged. The input and output projections are ordinary linear layers in both models.

### Training procedure

Both models are trained as ten-class classifiers using:

- **Dataset:** FashionMNIST
- **Hidden features:** 64
- **Number of internal layers:** 100
- **Training epochs:** 5
- **Batch size:** 256
- **Loss function:** Cross-entropy loss
- **Optimizer:** Adam (`torch.optim.Adam`)
- **Learning rate:** 0.001

The initialization standard deviation of the internal weights is varied across experiments. For the U(1) case, the rescaled initialization parameter is defined as $\sigma_W=\mathrm{std}\sqrt{N},$ so that the theoretical phase transition occurs at $\sigma_W=1$. For each initialization scale, both architectures are trained and their test accuracies are recorded.

### Order parameter and comparison with the paper

In addition to the classification experiment, the order parameter is measured as a function of the initialization scale. This measurement is performed independently of training, using freshly initialized equivariant networks. Following the paper, the order parameter is averaged over the final 30 hidden layers. It is then plotted alongside the classification test accuracy, allowing the relationship between the SSB transition and trainability to be investigated.

The resulting figure is intended as a partial reproduction of **Figure 3 (left panel)** of the paper. To reduce computational costs, some of the experimental settings have been reduced compared with the original experiment:

| Parameter | Paper | This project |
|---|---:|---:|
| Weight standard deviations (training) | 8 | 10 |
| Random seeds | 5 | 1 |
| Order-parameter standard deviations | 50 | 10 |
| Order-parameter repetitions | 200 | 20 |
| Hidden features | 64 | 64 |
| Internal layers | 100 | 100 |
| Training epochs | 5 | 5 |

The results illustrate the main qualitative observation of the paper: the U(1)-equivariant model achieves nonzero and substantial test accuracy in the symmetry-broken phase, whereas the generic non-equivariant model fails to train effectively in this deep-network setting and remains close to chance-level performance. Furthermore, the order parameter starts increasing around the same critical initialization scale at which the equivariant model becomes trainable.

## References

- N. Iqbal, T. A. Keller, Y. Song, T. Miyato and M. Welling, [Spontaneous symmetry breaking and Goldstone modes for deep information propagation](https://arxiv.org/abs/2605.14685), 2026.
- [Original paper implementation and code repository](https://github.com/nabiliqbal/ssb-goldstone-deep-info-prop).
