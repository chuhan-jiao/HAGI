import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.interpolate import PchipInterpolator, interp1d

from diff_models import diff_CSDI_xattn, DiffusionTransformerGazeImputer, DiffusionTransformerGazeGenerator



class hagi_base(nn.Module):
    def __init__(self, target_dim, config, device):
        super().__init__()
        self.device = device
        self.target_dim = target_dim

        self.emb_time_dim = config["model"]["timeemb"]
        self.emb_feature_dim = config["model"]["featureemb"]
        self.is_unconditional = config["model"]["is_unconditional"]
        self.target_strategy = config["model"]["target_strategy"]
        self.use_head = config['model']['head_type'] is not None
        self.loss_type = config['model']['loss_type']
        self.loss_lambda = config['model']['loss_lambda']
        self.min_mask_ratio = config['model']['min_mask_ratio']
        self.interpo = config['model']['interpo']
        self.early_fusion = config['model']['early_fusion']

        print("loss_type:", self.loss_type)

        self.emb_total_dim = self.emb_time_dim + self.emb_feature_dim
        if self.is_unconditional == False:
            self.emb_total_dim += 1  # for conditional mask
        self.embed_layer = nn.Embedding(
            num_embeddings=self.target_dim, embedding_dim=self.emb_feature_dim
        )
        
        xattn_dim = 0

        
        if self.use_head:
            self.fourier_enc_freqs = 3
            if config['model']['head_type'] == 'mix':
                d_head = 24
            elif config['model']['head_type'] == 'Rotation':
                d_head = 9
            elif config['model']['head_type'] == 'Translation':
                d_head = 3
            else:
                d_head = 12
            d_cond_head = d_head + d_head * self.fourier_enc_freqs * 2
            self.head_process_layer = nn.Linear(d_cond_head, self.target_dim)
            if not self.early_fusion:
                self.emb_total_dim += 1
            xattn_dim +=1


        config_diff = config["diffusion"]
        self.xattn = config['diffusion']['xattn']
        config_diff["side_dim"] = self.emb_total_dim

        input_dim = 1 if self.is_unconditional == True else 2
        

        self.diffmodel = diff_CSDI_xattn(config_diff, input_dim, kv_dim=xattn_dim)

        # parameters for diffusion models
        self.num_steps = config_diff["num_steps"]
        if config_diff["schedule"] == "quad":
            self.beta = np.linspace(
                config_diff["beta_start"] ** 0.5, config_diff["beta_end"] ** 0.5, self.num_steps
            ) ** 2
        elif config_diff["schedule"] == "linear":
            self.beta = np.linspace(
                config_diff["beta_start"], config_diff["beta_end"], self.num_steps
            )

        self.alpha_hat = 1 - self.beta
        self.alpha = np.cumprod(self.alpha_hat)
        self.alpha_torch = torch.tensor(self.alpha).float().to(self.device).unsqueeze(1).unsqueeze(1)

    def time_embedding(self, pos, d_model=128):
        pe = torch.zeros(pos.shape[0], pos.shape[1], d_model).to(self.device)
        position = pos.unsqueeze(2)
        div_term = 1 / torch.pow(
            10000.0, torch.arange(0, d_model, 2).to(self.device) / d_model
        )
        pe[:, :, 0::2] = torch.sin(position * div_term)
        pe[:, :, 1::2] = torch.cos(position * div_term)
        return pe
    def fourier_encode(self, x,  freqs):
        """Apply Fourier encoding to a tensor."""
        *batch_axes, x_dim = x.shape
        coeffs = 2.0 ** torch.arange(freqs, device=x.device)
        scaled = (x[..., None] * coeffs).reshape((*batch_axes, x_dim * freqs))
        return torch.cat(
            [
                x,
                torch.sin(torch.cat([scaled, scaled + torch.pi / 2.0], dim=-1)),
            ],
            dim=-1,
        )

    def get_randmask(self, observed_mask):
        rand_for_mask = torch.rand_like(observed_mask) * observed_mask
        rand_for_mask = rand_for_mask.reshape(len(rand_for_mask), -1)
        for i in range(len(observed_mask)):
            while True:
                sample_ratio = np.random.rand()  # missing ratio
                if sample_ratio >= self.min_mask_ratio:
                    break
            num_observed = observed_mask[i].sum().item()
            num_masked = round(num_observed * sample_ratio)
            rand_for_mask[i][rand_for_mask[i].topk(num_masked).indices] = -1
        cond_mask = (rand_for_mask > 0).reshape(observed_mask.shape).float()
        return cond_mask
    
    def interpo_observation(self, observed_tp, cond_mask, method = 'linear'):
        
        observed_tp_rad = torch.asin(observed_tp).permute(0,2,1).cpu().numpy()
        interpo_tp_rad = observed_tp_rad.copy()
        for i in range(len(observed_tp_rad)):
            gaze = observed_tp_rad[i]
            mask = cond_mask[i][0].cpu().numpy()
            valid_indices = np.where(mask==1)[0]
            
            if len(valid_indices)==0:
                interpo_tp_rad[i] = np.zeros_like(gaze)
            elif len(valid_indices) == 1:
                interpo_tp_rad[i] = np.array([gaze[valid_indices[0]] for i in range(len(gaze))])
            else:
                f_pitch = interp1d(valid_indices, gaze[valid_indices][:,0], kind = method, fill_value = 'extrapolate')
                f_yaw = interp1d(valid_indices, gaze[valid_indices][:,1], kind = method, fill_value = 'extrapolate')
                
                query_indices = np.where(mask==0)[0]
                
                interpo_pitch = f_pitch(query_indices)
                interpo_yaw = f_yaw(query_indices)
                
                interpo_gaze = np.array([interpo_pitch, interpo_yaw]).T
                
                assert np.sum(np.isnan(interpo_gaze))==0
                
                interpo_tp_rad[i][query_indices] = interpo_gaze
            
        interpo_tp_rad = torch.sin(torch.FloatTensor(interpo_tp_rad)).to(observed_tp.device)
        return interpo_tp_rad.permute(0,2,1)    

    def update_gazemask(self, gaze_mask):
        new_mask = [gaze_mask for i in range(self.target_dim)]
        new_mask = torch.cat(new_mask, dim = 1)
        return new_mask
        

    def get_side_info(self, observed_tp, cond_mask, cond_info = None):
        B, K, L = cond_mask.shape

        time_embed = self.time_embedding(observed_tp, self.emb_time_dim)  # (B,L,emb)
        time_embed = time_embed.unsqueeze(2).expand(-1, -1, K, -1)
        feature_embed = self.embed_layer(
            torch.arange(self.target_dim).to(self.device)
        )  # (K,emb)
        feature_embed = feature_embed.unsqueeze(0).unsqueeze(0).expand(B, L, -1, -1)

        side_info = torch.cat([time_embed, feature_embed], dim=-1)  # (B,L,K,*)
        side_info = side_info.permute(0, 3, 2, 1)  # (B,*,K,L)

        if self.is_unconditional == False:
            side_mask = cond_mask.unsqueeze(1)  # (B,1,K,L)
            if cond_info is not None and not self.early_fusion:
                side_info = torch.cat([side_info, side_mask, cond_info], dim=1)
            else:
                side_info = torch.cat([side_info, side_mask], dim=1)

        return side_info

    def calc_loss_valid(
        self, observed_data, cond_mask, observed_mask, side_info, is_train, cond_info=None
    ):
        loss_sum = 0
        for t in range(self.num_steps):  # calculate loss for all t
            loss = self.calc_loss(
                observed_data, cond_mask, observed_mask, side_info, is_train, set_t=t, cond_info=cond_info
            )
            loss_sum += loss.detach()
        return loss_sum / self.num_steps

    def calc_loss(
        self, observed_data, cond_mask, observed_mask, side_info, is_train, set_t=-1, cond_info=None
    ):
        B, K, L = observed_data.shape
        if is_train != 1:  # for validation
            t = (torch.ones(B) * set_t).long().to(self.device)
        else:
            t = torch.randint(0, self.num_steps, [B]).to(self.device)
        current_alpha = self.alpha_torch[t]  # (B,1,1)
        noise = torch.randn_like(observed_data)
        noisy_data = (current_alpha ** 0.5) * observed_data + (1.0 - current_alpha) ** 0.5 * noise

        total_input = self.set_input_to_diffmodel(noisy_data, observed_data, cond_mask)
        predicted = self.diffmodel(total_input, side_info, t, cond_info)  # (B,K,L)

        if self.loss_type == 'partcial_noise':
            target_mask = observed_mask - cond_mask
            residual = (noise - predicted) * target_mask
            num_eval = target_mask.sum()
            loss = (residual ** 2).sum() / (num_eval if num_eval > 0 else 1)
        elif self.loss_type == 'full_noise':
            loss = F.mse_loss(predicted, noise)
        elif self.loss_type == 'partcial_degree':
            target_mask = observed_mask - cond_mask
            denoised_data = (noisy_data - ((1.0 - current_alpha) ** 0.5 * predicted)) / (current_alpha ** 0.5)
            denoised_data = denoised_data.clamp(-1, 1)
            residual = (observed_data - denoised_data) * target_mask
            num_eval = target_mask.sum()
            loss = (residual ** 2).sum() / (num_eval if num_eval > 0 else 1)
        elif self.loss_type == "full_degree":
            denoised_data = (noisy_data - ((1.0 - current_alpha) ** 0.5 * predicted)) / (current_alpha ** 0.5)
            denoised_data = denoised_data.clamp(-1, 1)
            loss = F.mse_loss(denoised_data, observed_data)
        elif self.loss_type == 'partcial_mix':
            target_mask = observed_mask - cond_mask
            num_eval = target_mask.sum()
            denoised_data = (noisy_data - ((1.0 - current_alpha) ** 0.5 * predicted)) / (current_alpha ** 0.5)
            denoised_data = denoised_data.clamp(-1, 1)
            residual1 = (observed_data - denoised_data) * target_mask
            loss1 = (residual1 ** 2).sum() / (num_eval if num_eval > 0 else 1)
            residual2 = (noise - predicted) * target_mask
            loss2 = (residual2 ** 2).sum() / (num_eval if num_eval > 0 else 1)
            loss = loss1 + self.loss_lambda * loss2
        return loss

    def set_input_to_diffmodel(self, noisy_data, observed_data, cond_mask):
        if self.is_unconditional == True:
            total_input = noisy_data.unsqueeze(1)  # (B,1,K,L)
        else:
            if self.interpo:
                cond_obs = self.interpo_observation(observed_data, cond_mask).unsqueeze(1)
            else:
                cond_obs = (cond_mask * observed_data).unsqueeze(1)

            if "full" in self.loss_type:
                total_input = torch.cat([cond_obs, noisy_data.unsqueeze(1)], dim=1)  # (B,2,K,L)
            elif "partcial" in self.loss_type:
                noisy_target = ((1 - cond_mask) * noisy_data).unsqueeze(1)
                total_input = torch.cat([cond_obs, noisy_target], dim=1)  # (B,2,K,L)

        return total_input

    def impute(self, observed_data, cond_mask, side_info, n_samples, cond_info = None):
        B, K, L = observed_data.shape

        imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)

        for i in range(n_samples):
            # generate noisy observation for unconditional model
            if self.is_unconditional == True:
                noisy_obs = observed_data
                noisy_cond_history = []
                for t in range(self.num_steps):
                    noise = torch.randn_like(noisy_obs)
                    noisy_obs = (self.alpha_hat[t] ** 0.5) * noisy_obs + self.beta[t] ** 0.5 * noise
                    noisy_cond_history.append(noisy_obs * cond_mask)

            current_sample = torch.randn_like(observed_data)

            for t in range(self.num_steps - 1, -1, -1):
                if self.is_unconditional == True:
                    diff_input = cond_mask * noisy_cond_history[t] + (1.0 - cond_mask) * current_sample
                    diff_input = diff_input.unsqueeze(1)  # (B,1,K,L)
                else:
                    if self.interpo:
                        cond_obs = self.interpo_observation(observed_data, cond_mask).unsqueeze(1)
                    else:
                        cond_obs = (cond_mask * observed_data).unsqueeze(1)
                    #print("cond_obs:", cond_obs)
                    if "full" in self.loss_type:
                        diff_input = torch.cat([cond_obs, current_sample.unsqueeze(1)], dim=1)  # (B,2,K,L)
                    elif "partcial" in self.loss_type:
                        noisy_target = ((1 - cond_mask) * current_sample).unsqueeze(1)
                        diff_input = torch.cat([cond_obs, noisy_target], dim=1)  # (B,2,K,L)
                predicted = self.diffmodel(diff_input, side_info, torch.tensor([t]).to(self.device), cond_info)

                coeff1 = 1 / self.alpha_hat[t] ** 0.5
                coeff2 = (1 - self.alpha_hat[t]) / (1 - self.alpha[t]) ** 0.5
                current_sample = coeff1 * (current_sample - coeff2 * predicted)

                if t > 0:
                    noise = torch.randn_like(current_sample)
                    sigma = (
                        (1.0 - self.alpha[t - 1]) / (1.0 - self.alpha[t]) * self.beta[t]
                    ) ** 0.5
                    current_sample += sigma * noise

            imputed_samples[:, i] = current_sample.detach()
        return imputed_samples

    def forward(self, batch, is_train=1):
        
        processed_data = self.process_data(batch)

        if self.use_head:
            (
                observed_data,
                observed_mask,
                observed_tp,
                gt_mask,
                cut_length,
                head_info,
            ) = processed_data

        
        cond_info = None
        if self.use_head:
            head_info = self.fourier_encode(head_info, self.fourier_enc_freqs) #(bs, L, d_cond)
            head_info = F.relu(self.head_process_layer(head_info)) #(bs, L, K)
            head_info = head_info.permute(0, 2, 1)
            head_info = head_info.unsqueeze(1)
            cond_info = head_info

        
        if is_train == 0:
            cond_mask = 1 - gt_mask
        else:
            cond_mask = self.get_randmask(observed_mask)

        cond_mask = self.update_gazemask(cond_mask)
        observed_mask = self.update_gazemask(observed_mask)
        side_info = self.get_side_info(observed_tp, cond_mask, cond_info=cond_info)

        loss_func = self.calc_loss if is_train == 1 else self.calc_loss_valid

        return loss_func(observed_data, cond_mask, observed_mask, side_info, is_train, cond_info=cond_info)

    def evaluate(self, batch, n_samples):
        processed_data = self.process_data(batch)

        if self.use_head:
            (
                observed_data,
                observed_mask,
                observed_tp,
                gt_mask,
                cut_length,
                head_info,
            ) = processed_data


        with torch.no_grad():
            if self.use_head:
                head_info = self.fourier_encode(head_info, self.fourier_enc_freqs) #(bs, L, d_cond)
                head_info = F.relu(self.head_process_layer(head_info)) #(bs, L, K)
                head_info = head_info.permute(0, 2, 1)
                head_info = head_info.unsqueeze(1)
                cond_info = head_info


            cond_mask = 1 - gt_mask
            #print("cond:",cond_mask)
            target_mask = observed_mask - cond_mask
            #print("target:", target_mask)
            cond_mask = self.update_gazemask(cond_mask)
            #print(cond_mask)
            side_info = self.get_side_info(observed_tp, cond_mask, cond_info=cond_info)

            samples = self.impute(observed_data, cond_mask, side_info, n_samples, cond_info=cond_info)

            #for i in range(len(cut_length)):  # to avoid double evaluation
                #target_mask[i, ..., 0 : cut_length[i].item()] = 0
        return samples, observed_data, target_mask, observed_mask, observed_tp





class hagi(hagi_base):
    def __init__(self, config, device, target_dim):
        super(hagi, self).__init__(target_dim, config, device)

    def process_data(self, batch):
        observed_data = batch["observed_data"].to(self.device).float() #(bs, 150, 2)
        observed_mask = batch["observed_mask"].to(self.device).float() #(bs, 150,1)
        observed_tp = batch["timepoints"].to(self.device).float() #(bs, 150, 1)
        gt_mask = batch["gt_mask"].to(self.device).float() #(bs, 150, 1)

        '''if torch.sum(torch.isnan(observed_data)) > 0:
            print('detect nan')'''

        observed_data = observed_data.permute(0, 2, 1)
        observed_mask = observed_mask.permute(0, 2, 1)
        gt_mask = gt_mask.permute(0, 2, 1)

        cut_length = torch.zeros(len(observed_data)).long().to(self.device)

        processed_data = (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            cut_length,
        )


        if 'head_condition' in batch:
            head_direction = batch['head_condition'].to(self.device).float() #(bs, 150,12) or (bs, 150,24)

            processed_data = (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            cut_length,
            head_direction
        )          

        return processed_data 
    
    




class hagi_pp_base(nn.Module):
    def __init__(self, target_dim, config, device):
        super().__init__()
        self.device = device
        self.target_dim = target_dim

        self.emb_time_dim = config["model"]["timeemb"]
        self.emb_feature_dim = config["model"]["featureemb"]
        self.is_unconditional = config["model"]["is_unconditional"]
        self.target_strategy = config["model"]["target_strategy"]
        self.use_head = config['model']['head_type'] is not None
        self.use_lwrist = config['model']['lwrist_type'] is not None
        self.use_rwrist = config['model']['rwrist_type'] is not None
        self.loss_type = config['model']['loss_type']
        self.loss_lambda = config['model']['loss_lambda']
        self.min_mask_ratio = config['model']['min_mask_ratio']
        self.interpo = config['model']['interpo']
        self.early_fusion = config['model']['early_fusion']
        
        self.fourier = config['model']['fourier']
        
        self.generation = config['model']['generation']
        
        

        print("loss_type:", self.loss_type)

        self.emb_total_dim = self.emb_time_dim + self.emb_feature_dim
        if self.is_unconditional == False:
            self.emb_total_dim += 1  # for conditional mask
        self.embed_layer = nn.Embedding(
            num_embeddings=self.target_dim, embedding_dim=self.emb_feature_dim
        )
        
        config_diff = config["diffusion"]
        xattn_dim = 0

        
        if self.use_head:
            self.fourier_enc_freqs = 3
            if config['model']['head_type'] == 'mix':
                d_head = 24
            elif config['model']['head_type'] == 'Rotation':
                d_head = 9
            elif config['model']['head_type'] == 'Translation':
                d_head = 3
            else:
                d_head = 12
            if config['model']['fourier']:
                d_cond_head = d_head + d_head * self.fourier_enc_freqs * 2
            else:
                d_cond_head = d_head
            config_diff['motion_dim'] = d_cond_head

            xattn_dim +=1
        
        config_diff['rwrist_dim'] = 0
        config_diff['lwrist_dim'] = 0   
        if self.use_lwrist:
            print('use information from the left wrist')
            self.fourier_enc_freqs = 3
            if config['model']['lwrist_type'] == 'mix':
                d_lwrist = 24
            elif config['model']['lwrist_type'] == 'Rotation':
                d_lwrist = 9
            elif config['model']['lwrist_type'] == 'Translation':
                d_lwrist = 3
            else:
                d_lwrist = 12
            if config['model']['fourier']:
                d_cond_lwrist = d_lwrist + d_lwrist * self.fourier_enc_freqs * 2
            else:
                d_cond_lwrist = d_lwrist
            config_diff['lwrist_dim'] = d_cond_lwrist

            xattn_dim +=1
        
        if self.use_rwrist:
            print('use information from the right wrist')
            self.fourier_enc_freqs = 3
            if config['model']['rwrist_type'] == 'mix':
                d_rwrist = 24
            elif config['model']['rwrist_type'] == 'Rotation':
                d_rwrist = 9
            elif config['model']['rwrist_type'] == 'Translation':
                d_rwrist = 3
            else:
                d_rwrist = 12
            if config['model']['fourier']:
                d_cond_rwrist = d_rwrist + d_rwrist * self.fourier_enc_freqs * 2
            else:
                d_cond_rwrist = d_rwrist
            config_diff['rwrist_dim'] = d_cond_rwrist
            xattn_dim +=1

        
        self.xattn = config['diffusion']['xattn']
        config_diff["side_dim"] = self.emb_total_dim       
        config_diff['gaze_dim'] = 2
        config_diff['cond_dim'] = 2
        
        

        
        if self.generation:
            self.diffmodel = DiffusionTransformerGazeGenerator(config_diff)
        else:
            self.diffmodel = DiffusionTransformerGazeImputer(config_diff)

        # parameters for diffusion models
        self.num_steps = config_diff["num_steps"]
        if config_diff["schedule"] == "quad":
            self.beta = np.linspace(
                config_diff["beta_start"] ** 0.5, config_diff["beta_end"] ** 0.5, self.num_steps
            ) ** 2
        elif config_diff["schedule"] == "linear":
            self.beta = np.linspace(
                config_diff["beta_start"], config_diff["beta_end"], self.num_steps
            )

        self.alpha_hat = 1 - self.beta
        self.alpha = np.cumprod(self.alpha_hat)
        self.alpha_torch = torch.tensor(self.alpha).float().to(self.device).unsqueeze(1).unsqueeze(1)

    def time_embedding(self, pos, d_model=128):
        pe = torch.zeros(pos.shape[0], pos.shape[1], d_model).to(self.device)
        position = pos.unsqueeze(2)
        div_term = 1 / torch.pow(
            10000.0, torch.arange(0, d_model, 2).to(self.device) / d_model
        )
        pe[:, :, 0::2] = torch.sin(position * div_term)
        pe[:, :, 1::2] = torch.cos(position * div_term)
        return pe
    def fourier_encode(self, x,  freqs):
        """Apply Fourier encoding to a tensor."""
        *batch_axes, x_dim = x.shape
        coeffs = 2.0 ** torch.arange(freqs, device=x.device)
        scaled = (x[..., None] * coeffs).reshape((*batch_axes, x_dim * freqs))
        return torch.cat(
            [
                x,
                torch.sin(torch.cat([scaled, scaled + torch.pi / 2.0], dim=-1)),
            ],
            dim=-1,
        )

    def get_randmask(self, observed_mask):
        rand_for_mask = torch.rand_like(observed_mask) * observed_mask
        rand_for_mask = rand_for_mask.reshape(len(rand_for_mask), -1)
        for i in range(len(observed_mask)):
            while True:
                sample_ratio = np.random.rand()  # missing ratio
                if sample_ratio >= self.min_mask_ratio:
                    break
            num_observed = observed_mask[i].sum().item()
            num_masked = round(num_observed * sample_ratio)
            rand_for_mask[i][rand_for_mask[i].topk(num_masked).indices] = -1
        cond_mask = (rand_for_mask > 0).reshape(observed_mask.shape).float()
        return cond_mask
    
    def interpo_observation(self, observed_tp, cond_mask, method = 'linear'):
        
        observed_tp_rad = torch.asin(observed_tp).permute(0,2,1).cpu().numpy()
        interpo_tp_rad = observed_tp_rad.copy()
        for i in range(len(observed_tp_rad)):
            gaze = observed_tp_rad[i]
            mask = cond_mask[i][0].cpu().numpy()
            valid_indices = np.where(mask==1)[0]
            
            if len(valid_indices)==0:
                interpo_tp_rad[i] = np.zeros_like(gaze)
            elif len(valid_indices) == 1:
                interpo_tp_rad[i] = np.array([gaze[valid_indices[0]] for i in range(len(gaze))])
            else:
                f_pitch = interp1d(valid_indices, gaze[valid_indices][:,0], kind = method, fill_value = 'extrapolate')
                f_yaw = interp1d(valid_indices, gaze[valid_indices][:,1], kind = method, fill_value = 'extrapolate')
                
                query_indices = np.where(mask==0)[0]
                
                interpo_pitch = f_pitch(query_indices)
                interpo_yaw = f_yaw(query_indices)
                
                interpo_gaze = np.array([interpo_pitch, interpo_yaw]).T
                
                assert np.sum(np.isnan(interpo_gaze))==0
                
                interpo_tp_rad[i][query_indices] = interpo_gaze
            
        interpo_tp_rad = torch.sin(torch.FloatTensor(interpo_tp_rad)).to(observed_tp.device)
        return interpo_tp_rad.permute(0,2,1)    

    def update_gazemask(self, gaze_mask):
        new_mask = [gaze_mask for i in range(self.target_dim)]
        new_mask = torch.cat(new_mask, dim = 1)
        return new_mask
        

    def get_side_info(self, observed_tp, cond_mask):
        B, K, L = cond_mask.shape
        
        if self.is_unconditional == False:
            side_info = cond_mask.permute(0,2,1)  # (B,L,K)
    

        return side_info

    def calc_loss_valid(
        self, observed_data, cond_mask, observed_mask, side_info, is_train, head = None, lwrist = None, rwrist = None
    ):
        loss_sum = 0
        for t in range(self.num_steps):  # calculate loss for all t
            loss = self.calc_loss(
                observed_data, cond_mask, observed_mask, side_info, is_train, set_t=t, head = head, lwrist = lwrist, rwrist = rwrist
            )
            loss_sum += loss.detach()
        return loss_sum / self.num_steps

    def calc_loss(
        self, observed_data, cond_mask, observed_mask, side_info, is_train, set_t=-1, head = None, lwrist = None, rwrist = None
    ):
        B, K, L = observed_data.shape
        if is_train != 1:  # for validation
            t = (torch.ones(B) * set_t).long().to(self.device)
        else:
            t = torch.randint(0, self.num_steps, [B]).to(self.device)
        current_alpha = self.alpha_torch[t]  # (B,1,1)
        noise = torch.randn_like(observed_data)
        noisy_data = (current_alpha ** 0.5) * observed_data + (1.0 - current_alpha) ** 0.5 * noise

        if self.generation:
            noisy_gaze = noisy_data
            predicted = self.diffmodel(noisy_gaze.permute(0,2,1), head, t, wrist_left=lwrist, wrist_right=rwrist)
        else:
            noisy_gaze, cond_obs = self.set_input_to_diffmodel(noisy_data, observed_data, cond_mask)
            predicted = self.diffmodel(noisy_gaze.permute(0,2,1), cond_obs.permute(0,2,1), head, side_info, t, wrist_left=lwrist, wrist_right=rwrist)  # (B,K,L)
        predicted = predicted.permute(0,2,1)
        if self.generation:
            target_mask = observed_mask
            residual = (noise - predicted) * target_mask
            num_eval = target_mask.sum()
            loss = (residual ** 2).sum() / (num_eval if num_eval > 0 else 1)
        else:
            if self.loss_type == 'partcial_noise':
                target_mask = observed_mask - cond_mask
                residual = (noise - predicted) * target_mask
                num_eval = target_mask.sum()
                loss = (residual ** 2).sum() / (num_eval if num_eval > 0 else 1)
            elif self.loss_type == 'full_noise':
                loss = F.mse_loss(predicted, noise)
            elif self.loss_type == 'partcial_degree':
                target_mask = observed_mask - cond_mask
                denoised_data = (noisy_data - ((1.0 - current_alpha) ** 0.5 * predicted)) / (current_alpha ** 0.5)
                denoised_data = denoised_data.clamp(-1, 1)
                residual = (observed_data - denoised_data) * target_mask
                num_eval = target_mask.sum()
                loss = (residual ** 2).sum() / (num_eval if num_eval > 0 else 1)
            elif self.loss_type == "full_degree":
                denoised_data = (noisy_data - ((1.0 - current_alpha) ** 0.5 * predicted)) / (current_alpha ** 0.5)
                denoised_data = denoised_data.clamp(-1, 1)
                loss = F.mse_loss(denoised_data, observed_data)
            elif self.loss_type == 'partcial_mix':
                target_mask = observed_mask - cond_mask
                num_eval = target_mask.sum()
                denoised_data = (noisy_data - ((1.0 - current_alpha) ** 0.5 * predicted)) / (current_alpha ** 0.5)
                denoised_data = denoised_data.clamp(-1, 1)
                residual1 = (observed_data - denoised_data) * target_mask
                loss1 = (residual1 ** 2).sum() / (num_eval if num_eval > 0 else 1)
                residual2 = (noise - predicted) * target_mask
                loss2 = (residual2 ** 2).sum() / (num_eval if num_eval > 0 else 1)
                loss = loss1 + self.loss_lambda * loss2
        return loss

    def set_input_to_diffmodel(self, noisy_data, observed_data, cond_mask):
        if self.is_unconditional == True:
            total_input = noisy_data  # (B,K,L)
        else:
            if self.interpo:
                cond_obs = self.interpo_observation(observed_data, cond_mask)
            else:
                cond_obs = (cond_mask * observed_data)

            if "full" in self.loss_type:
                return noisy_data, cond_obs
            elif "partcial" in self.loss_type:
                noisy_target = ((1 - cond_mask) * noisy_data) # (B,K,L)
                return noisy_target, cond_obs


        

    def impute(self, observed_data, cond_mask, side_info, n_samples, head = None, lwrist = None, rwrist = None):
        B, K, L = observed_data.shape

        imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)

        for i in range(n_samples):
            # generate noisy observation for unconditional model
            if self.is_unconditional == True:
                noisy_obs = observed_data
                noisy_cond_history = []
                for t in range(self.num_steps):
                    noise = torch.randn_like(noisy_obs)
                    noisy_obs = (self.alpha_hat[t] ** 0.5) * noisy_obs + self.beta[t] ** 0.5 * noise
                    noisy_cond_history.append(noisy_obs * cond_mask)

            current_sample = torch.randn_like(observed_data)

            for t in range(self.num_steps - 1, -1, -1):
                if self.is_unconditional == True:
                    diff_input = cond_mask * noisy_cond_history[t] + (1.0 - cond_mask) * current_sample
                    diff_input = diff_input.unsqueeze(1)  # (B,1,K,L)
                else:
                    if self.interpo:
                        cond_obs = self.interpo_observation(observed_data, cond_mask)
                    else:
                        cond_obs = (cond_mask * observed_data)
                    #print("cond_obs:", cond_obs)
                if self.generation:
                    noisy_target = current_sample
                    predicted = self.diffmodel(noisy_target.permute(0,2,1), head, torch.tensor([t]).to(self.device), wrist_left=lwrist, wrist_right=rwrist)
                else:
                    if "full" in self.loss_type:
                        diff_input = torch.cat([cond_obs, current_sample.unsqueeze(1)], dim=1)  # (B,2,K,L)
                    elif "partcial" in self.loss_type:
                        noisy_target = ((1 - cond_mask) * current_sample) # (B,K,L)
                       # print(noisy_target.shape, cond_obs.shape, side_info.shape)
                        diff_input = torch.cat([cond_obs, noisy_target], dim=1)  # (B,2,K,L)
                    predicted = self.diffmodel(noisy_target.permute(0,2,1), cond_obs.permute(0,2,1), head, side_info, torch.tensor([t]).to(self.device), wrist_left=lwrist, wrist_right=rwrist)
                predicted = predicted.permute(0,2,1)

                coeff1 = 1 / self.alpha_hat[t] ** 0.5
                coeff2 = (1 - self.alpha_hat[t]) / (1 - self.alpha[t]) ** 0.5
                current_sample = coeff1 * (current_sample - coeff2 * predicted)

                if t > 0:
                    noise = torch.randn_like(current_sample)
                    sigma = (
                        (1.0 - self.alpha[t - 1]) / (1.0 - self.alpha[t]) * self.beta[t]
                    ) ** 0.5
                    current_sample += sigma * noise

            imputed_samples[:, i] = current_sample.detach()
        return imputed_samples

    def forward(self, batch, is_train=1):
        
        processed_data = self.process_data(batch)
        if self.use_head and self.use_lwrist and self.use_rwrist:
            (
                observed_data,
                observed_mask,
                observed_tp,
                gt_mask,   
                cut_length,
                head_info,
                lwrist_info,
                rwrist_info
            ) = processed_data
        elif self.use_head and self.use_lwrist and not self.use_rwrist:
            (
                observed_data,
                observed_mask,
                observed_tp,
                gt_mask,    
                cut_length,
                head_info,
                lwrist_info
            ) = processed_data
        elif self.use_head and not self.use_lwrist and self.use_rwrist:
            (
                observed_data,
                observed_mask,
                observed_tp,
                gt_mask,
                cut_length,
                head_info,
                rwrist_info
            ) = processed_data
        elif self.use_head and not self.use_lwrist and not self.use_rwrist:
            (
                observed_data,
                observed_mask,
                observed_tp,
                gt_mask,
                cut_length,
                head_info,
            ) = processed_data

        cond_info = None
        head_condition = None
        lwrist_condition = None
        rwrist_condition = None
        if self.use_head:
            if self.fourier:
                head_condition = self.fourier_encode(head_info, self.fourier_enc_freqs) #(bs, L, d_cond)
            else:
                head_condition = head_info

        
        if self.use_lwrist:
            if self.fourier:
                lwrist_condition = self.fourier_encode(lwrist_info, self.fourier_enc_freqs) #(bs, L, d_cond)
            else:
                lwrist_condition = lwrist_info

        
        if self.use_rwrist:
            if self.fourier:
                rwrist_condition = self.fourier_encode(rwrist_info, self.fourier_enc_freqs) #(bs, L, d_cond)
            else:
                rwrist_condition = rwrist_info
            
        if is_train == 0:
            cond_mask = 1 - gt_mask
        else:
            cond_mask = self.get_randmask(observed_mask)

        cond_mask = self.update_gazemask(cond_mask)
        observed_mask = self.update_gazemask(observed_mask)
        side_info = self.get_side_info(observed_tp, cond_mask)

        loss_func = self.calc_loss if is_train == 1 else self.calc_loss_valid

        return loss_func(observed_data, cond_mask, observed_mask, side_info, is_train, head = head_condition, lwrist=lwrist_condition, rwrist=rwrist_condition)

    def evaluate(self, batch, n_samples):
        processed_data = self.process_data(batch)
        if self.use_head and not self.use_lwrist and not self.use_rwrist:
            (
                observed_data,
                observed_mask,
                observed_tp,
                gt_mask,
                cut_length,
                head_info,
            ) = processed_data
        elif self.use_head and self.use_lwrist and self.use_rwrist:
            (
                observed_data,
                observed_mask,
                observed_tp,
                gt_mask,   
                cut_length,
                head_info,
                lwrist_info,
                rwrist_info
            ) = processed_data
        elif self.use_head and self.use_lwrist and not self.use_rwrist:
            (
                observed_data,
                observed_mask,
                observed_tp,
                gt_mask,    
                cut_length,
                head_info,
                lwrist_info
            ) = processed_data
        elif self.use_head and not self.use_lwrist and self.use_rwrist:
            (
                observed_data,
                observed_mask,
                observed_tp,
                gt_mask,
                cut_length,
                head_info,
                rwrist_info
            ) = processed_data

        with torch.no_grad():
            head_condition = None
            lwrist_condition = None
            rwrist_condition = None
            if self.use_head:
                if self.fourier:
                    head_condition = self.fourier_encode(head_info, self.fourier_enc_freqs) #(bs, L, d_cond)
                else:
                    head_condition = head_info

            
            if self.use_lwrist:
                if self.fourier:
                    lwrist_condition = self.fourier_encode(lwrist_info, self.fourier_enc_freqs) #(bs, L, d_cond)
                else:
                    lwrist_condition = lwrist_info

            
            if self.use_rwrist:
                if self.fourier:
                    rwrist_condition = self.fourier_encode(rwrist_info, self.fourier_enc_freqs) #(bs, L, d_cond)
                else:
                    rwrist_condition = rwrist_info

            

            cond_mask = 1 - gt_mask
            #print("cond:",cond_mask)
            target_mask = observed_mask - cond_mask
            #print("target:", target_mask)
            cond_mask = self.update_gazemask(cond_mask)
            #print(cond_mask)
            side_info = self.get_side_info(observed_tp, cond_mask)

            samples = self.impute(observed_data, cond_mask, side_info, n_samples, head = head_condition, lwrist=lwrist_condition, rwrist=rwrist_condition)

            #for i in range(len(cut_length)):  # to avoid double evaluation
                #target_mask[i, ..., 0 : cut_length[i].item()] = 0
        return samples, observed_data, target_mask, observed_mask, observed_tp



class hagi_pp(hagi_pp_base):
    def __init__(self, config, device, target_dim):
        super(hagi_pp, self).__init__(target_dim, config, device)

    def process_data(self, batch):
        observed_data = batch["observed_data"].to(self.device).float() #(bs, 150, 2)
        observed_mask = batch["observed_mask"].to(self.device).float() #(bs, 150,1)
        observed_tp = batch["timepoints"].to(self.device).float() #(bs, 150, 1)
        gt_mask = batch["gt_mask"].to(self.device).float() #(bs, 150, 1)

        '''if torch.sum(torch.isnan(observed_data)) > 0:
            print('detect nan')'''

        observed_data = observed_data.permute(0, 2, 1)
        observed_mask = observed_mask.permute(0, 2, 1)
        gt_mask = gt_mask.permute(0, 2, 1)

        cut_length = torch.zeros(len(observed_data)).long().to(self.device)

        processed_data = (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            cut_length,
        )


        if 'head_condition' in batch:
            head_direction = batch['head_condition'].to(self.device).float() #(bs, 150,12) or (bs, 150,24)
            processed_data = (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            cut_length,
            head_direction
        )     
            
        
        if 'head_condition' in batch and 'lwrist_condition' in batch:
            head_direction = batch['head_condition'].to(self.device).float() 
            lwrist_condition = batch['lwrist_condition'].to(self.device).float()
            processed_data = (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            cut_length,
            head_direction,
            lwrist_condition
            )
        
        if 'head_condition' in batch and 'rwrist_condition' in batch:
            head_direction = batch['head_condition'].to(self.device).float() 
            rwrist_condition = batch['rwrist_condition'].to(self.device).float() 
            processed_data = (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            cut_length,
            head_direction,
            rwrist_condition
            )
        if 'head_condition' in batch and 'lwrist_condition' in batch and 'rwrist_condition' in batch:
            head_direction = batch['head_condition'].to(self.device).float() 
            lwrist_condition = batch['lwrist_condition'].to(self.device).float() 
            rwrist_condition = batch['rwrist_condition'].to(self.device).float() 
            processed_data = (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            cut_length,
            head_direction,
            lwrist_condition,
            rwrist_condition
            )
        return processed_data 