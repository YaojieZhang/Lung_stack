import torch
import numpy as np
import torch.nn.functional as F

from torch import nn
from transformers import PreTrainedModel
from transformers.activations import ACT2FN
from .configuration_gmvae import GMVAEConfig
from transformers.modeling_outputs import ModelOutput
from transformers.models.llama import LlamaModel


class GumbelSoftmax(nn.Module):
    def __init__(self, config: GMVAEConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_classes = config.num_classes
        self.device = None  # placeholder
        self.logits = nn.Linear(self.hidden_size, self.num_classes)
     
    def sample_gumbel(
        self,
        shape: torch.Tensor,
        eps=1e-20
    ) -> torch.Tensor:
        U = torch.rand(shape).to(self.device)
        return -torch.log(-torch.log(U + eps) + eps)

    def gumbel_softmax_sample(
        self,
        logits: torch.Tensor,
        temperature: float = 1.0
    ) -> torch.Tensor:
        y = logits + self.sample_gumbel(logits.size())
        return F.softmax(y / temperature, dim=-1)

    def gumbel_softmax(
        self, 
        logits: torch.Tensor, 
        temperature: float = 1.0, 
        hard: bool = False
    ) -> torch.Tensor:
        """
        ST-gumple-softmax
        input: [*, n_class]
        return: flatten --> [*, n_class] an one-hot vector
        """
        y = self.gumbel_softmax_sample(logits, temperature)

        if not hard:
            return y

        shape = y.size()
        _, ind = y.max(dim=-1)
        y_hard = torch.zeros_like(y).view(-1, shape[-1])
        y_hard.scatter_(1, ind.view(-1, 1), 1)
        y_hard = y_hard.view(*shape)
        # Set gradients w.r.t. y_hard gradients w.r.t. y
        y_hard = (y_hard - y).detach() + y
        return y_hard 
  
    def forward(
        self, 
        x: torch.Tensor, 
        temperature: float = 1.0, 
        hard: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.device = x.device
        logits = self.logits(x).view(-1, self.num_classes)
        prob = F.softmax(logits, dim=-1)
        y = self.gumbel_softmax(logits, temperature, hard)
        return logits, prob, y


class Gaussian(nn.Module):
    def __init__(self, config: GMVAEConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.latent_size = config.latent_size
        self.mu = nn.Linear(self.hidden_size, self.latent_size)
        self.var = nn.Linear(self.hidden_size, self.latent_size)

    def reparameterize(
        self, 
        mu: torch.Tensor, 
        var: torch.Tensor,
        eps: float = 1e-10
    ) -> torch.Tensor:
        std = torch.sqrt(var + eps)
        noise = torch.randn_like(std)
        return mu + noise * std

    def forward(
        self, 
        x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu = self.mu(x)
        var = F.softplus(self.var(x))
        z = self.reparameterize(mu, var)
        return mu, var, z


class InferenceNet(nn.Module):
    def __init__(self, config: GMVAEConfig):
        super().__init__()
        self.input_size = config.input_size
        self.hidden_size = config.hidden_size
        self.act_fn = ACT2FN[config.hidden_act]
        self.num_classes = config.num_classes

        # q(y|x)
        self.inference_qyx = nn.ModuleList([
            nn.Linear(self.input_size, self.hidden_size),
            self.act_fn,
            nn.Linear(self.hidden_size, self.hidden_size),
            self.act_fn,
            GumbelSoftmax(config)
        ])

        # q(z|x,y)
        self.inference_qzxy = nn.ModuleList([
            nn.Linear(self.input_size + self.num_classes, self.hidden_size),
            self.act_fn,
            nn.Linear(self.hidden_size, self.hidden_size),
            self.act_fn,
            Gaussian(config)
        ])

    def qyx(
        self, 
        x: torch.Tensor, 
        temperature: float = 1.0, 
        hard: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        for layer in self.inference_qyx:
            if isinstance(layer, GumbelSoftmax):
                x = layer(x, temperature, hard)
            else:
                x = layer(x)
        return x  # logits, prob, y

    def qzxy(
        self, 
        x: torch.Tensor, 
        y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        concat = torch.cat([x, y], dim=-1)
        for layer in self.inference_qzxy:
            concat = layer(concat)
        return concat  # mu, var, z

    def forward(
        self, 
        x: torch.Tensor,
        temperature: float = 1.0,
        hard: bool = False
    ) -> dict[str, torch.Tensor]:
        # q(y|x)
        logits, prob, y = self.qyx(x, temperature, hard)

        # q(z|x,y)
        mu, var, z = self.qzxy(x, y)

        output = {
            "mean": mu,
            "var": var,
            "gaussian": z,
            "logits": logits,
            "prob_cat": prob,  # logits after softmax
            "categorical": y  # gumbel_softmax output
        }
        return output


class GenerativeNet(nn.Module):
    def __init__(self, config: GMVAEConfig):
        super().__init__()
        self.input_size = config.input_size
        self.num_classes = config.num_classes
        self.latent_size = config.latent_size
        self.hidden_size = config.hidden_size
        self.act_fn = ACT2FN[config.hidden_act]

        # p(z|y)
        self.y_mu = nn.Linear(self.num_classes, self.latent_size)
        self.y_var = nn.Linear(self.num_classes, self.latent_size)

        # p(x|z)
        self.generative_pxz = nn.ModuleList([
            nn.Linear(self.latent_size, self.hidden_size),
            self.act_fn,
            nn.Linear(self.hidden_size, self.hidden_size),
            self.act_fn,
            nn.Linear(self.hidden_size, self.input_size),
        ])

    def pzy(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y_mu = self.y_mu(y)
        y_var = F.softplus(self.y_var(y))
        return y_mu, y_var

    def pxz(self, z: torch.Tensor) -> torch.Tensor:
        for layer in self.generative_pxz:
            z = layer(z)
        return z
    
    def forward(self, z: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
        # p(z|y)
        y_mu, y_var = self.pzy(y)

        # p(x|z)
        x_rec = self.pxz(z)

        output = {
            "y_mean": y_mu,
            "y_var": y_var,
            "x_rec": x_rec
        }
        return output


class GMVAEPretrainedModel(PreTrainedModel):
    config: GMVAEConfig

    def _init_weights(self, module):
        pass  # Using pytorch default initialization.


class GMVAENetOutput(ModelOutput):
    mean: torch.Tensor = None  # q(z|x,y) mean
    var: torch.Tensor = None  # q(z|x,y) variance
    gaussian: torch.Tensor = None  # q(z|x,y) sample
    logits: torch.Tensor = None  # q(y|x) logits
    prob_cat: torch.Tensor = None  # q(y|x) logits after softmax
    categorical: torch.Tensor = None  # q(y|x) gumbel_softmax output
    y_mean: torch.Tensor = None  # p(z|y) mean
    y_var: torch.Tensor = None  # p(z|y) variance
    x_rec: torch.Tensor = None  # p(x|z) reconstruction


class GMVAENet(GMVAEPretrainedModel):
    def __init__(self, config: GMVAEConfig):
        super().__init__()
        self.inference_net = InferenceNet(config)
        self.generative_net = GenerativeNet(config)

        # losses
        self.w_rec = config.w_rec
        self.w_gauss = config.w_gauss
        self.w_cat = config.w_cat
        self.losses = LossFunctions()

        # initialize weights and apply final processing
        self.post_init()

    def forward(
        self, 
        x: torch.Tensor,
        temperature: float = 1.0,
        hard: bool = False
    ) -> GMVAENetOutput:
        x = x.view(x.size(0), -1)
        out_inf = self.inference_net(x, temperature, hard)
        z, y = out_inf["gaussian"], out_inf["categorical"]
        out_gen = self.generative_net(z, y)

        return GMVAENetOutput(
            mean=out_inf["mean"],
            var=out_inf["var"],
            gaussian=out_inf["gaussian"],
            logits=out_inf["logits"],
            prob_cat=out_inf["prob_cat"],
            categorical=out_inf["categorical"],
            y_mean=out_gen["y_mean"],
            y_var=out_gen["y_var"],
            x_rec=out_gen["x_rec"]
        )

    def compute_loss(
        self, 
        model_output: GMVAENetOutput, 
        x: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Method defining the loss functions derived from the variational lower bound
        Args:
            x: (array) corresponding array containing the input data
            model_output: (GMVAENetOutput) contains the output of the GMVAE model

        Returns:
            loss_dic: (dict) contains the values of each loss function and predictions
        """
        # obtain network variables
        z, x_rec = model_output.gaussian, model_output.x_rec 
        logits, prob_cat = model_output.logits, model_output.prob_cat
        y_mu, y_var = model_output.y_mean, model_output.y_var
        mu, var = model_output.mean, model_output.var
        
        # reconstruction loss
        loss_rec = self.losses.mean_squared_error(x, x_rec)

        # gaussian loss
        loss_gauss = self.losses.gaussian_loss(z, mu, var, y_mu, y_var)

        # categorical loss
        loss_cat = -self.losses.entropy(logits, prob_cat) - np.log(0.1)

        # total loss
        loss_total = self.w_rec * loss_rec + self.w_gauss * loss_gauss + self.w_cat * loss_cat

        # obtain predictions
        _, predicted_labels = torch.max(logits, dim=1)

        loss_dic = {
            'total': loss_total, 
            'predicted_labels': predicted_labels,
            'reconstruction': loss_rec,
            'gaussian': loss_gauss,
            'categorical': loss_cat
        }
        return loss_dic


class LossFunctions:
    eps: 1e-8

    def mean_squared_error(self, real, predictions):
        """Mean Squared Error between the true and predicted outputs
            loss = (1/n)*Σ(real - predicted)^2

        Args:
            real: (array) corresponding array containing the true labels
            predictions: (array) corresponding array containing the predicted labels
    
        Returns:
            output: (array/float) depending on average parameters the result will be the mean
                                    of all the sample losses or an array with the losses per sample
        """
        loss = (real - predictions).pow(2)
        return loss.sum(-1).mean()

    def entropy(self, logits, targets):
        """Entropy loss
            loss = (1/n) * -Σ targets*log(predicted)

        Args:
            logits: (array) corresponding array containing the logits of the categorical variable
            targets: (array) corresponding array containing the true labels
    
        Returns:
            output: (array/float) depending on average parameters the result will be the mean
                                    of all the sample losses or an array with the losses per sample
        """
        log_q = F.log_softmax(logits, dim=-1)
        return -torch.mean(torch.sum(targets * log_q, dim=-1))

    def log_normal(self, x, mu, var):
        """Logarithm of normal distribution with mean=mu and variance=var
            log(x|μ, σ^2) = loss = -0.5 * Σ log(2π) + log(σ^2) + ((x - μ)/σ)^2

        Args:
            x: (array) corresponding array containing the input
            mu: (array) corresponding array containing the mean 
            var: (array) corresponding array containing the variance

        Returns:
            output: (array/float) depending on average parameters the result will be the mean
                                of all the sample losses or an array with the losses per sample
        """
        if self.eps > 0.0:
            var = var + self.eps
        return -0.5 * torch.sum(
            np.log(2.0 * np.pi) + torch.log(var) + torch.pow(x - mu, 2) / var, dim=-1)


    def gaussian_loss(self, z, z_mu, z_var, z_mu_prior, z_var_prior):
        """Variational loss when using labeled data without considering reconstruction loss
            loss = log q(z|x,y) - log p(z) - log p(y)

        Args:
            z: (array) array containing the gaussian latent variable
            z_mu: (array) array containing the mean of the inference model
            z_var: (array) array containing the variance of the inference model
            z_mu_prior: (array) array containing the prior mean of the generative model
            z_var_prior: (array) array containing the prior variance of the generative mode
            
        Returns:
            output: (array/float) depending on average parameters the result will be the mean
                                    of all the sample losses or an array with the losses per sample
        """
        loss = self.log_normal(z, z_mu, z_var) - self.log_normal(z, z_mu_prior, z_var_prior)
        return loss.mean()