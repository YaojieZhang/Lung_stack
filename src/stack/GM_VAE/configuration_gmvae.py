from transformers import PretrainedConfig

# temperature decay:
# - current_temp = np.maximum(init_temp * np.exp(-decay_rate * current_epoch), min_temp)
# - decay_rate = -np.log(init_temp / min_temp) / target_epochs
# - target_epochs = total_epochs // 2  # half-life decay

class GMVAEConfig(PretrainedConfig):
    model_type = "GMVAE"

    def __init__(
        self,
        input_size: int = 784,
        hidden_size: int = 512,
        hidden_act: str = "relu",
        latent_size: int = 64,
        num_classes: int = 10,
        w_rec: float = 1.0,
        w_gauss: float = 1.0,
        w_cat: float = 1.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.hidden_act = hidden_act
        self.latent_size = latent_size
        self.num_classes = num_classes
        self.w_rec = w_rec
        self.w_gauss = w_gauss
        self.w_cat = w_cat