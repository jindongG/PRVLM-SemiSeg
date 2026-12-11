import copy
import logging
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.measure import label

from model.CLIP.clip import clip
from model.CoOp import PromptMaker
from model.MC_CLIP import MC_Clip_3D
from prediction import test_calculate_metric
from utils.losses import DiceLoss
from utils.prompt_bank import get_hard_negative_prompt_groups, get_prompt_groups


def LargestCC_pancreas(segmentation):
    batch_list = []
    for n in range(segmentation.shape[0]):
        n_prob = segmentation[n].detach().cpu().numpy()
        labels = label(n_prob)
        if labels.max() != 0:
            largest_cc = labels == np.argmax(np.bincount(labels.flat)[1:]) + 1
        else:
            largest_cc = n_prob
        batch_list.append(largest_cc)

    return torch.as_tensor(
        np.asarray(batch_list),
        device=segmentation.device,
        dtype=segmentation.dtype,
    )


def get_cut_mask(out, thres=0.5, nms=1):
    probs = F.softmax(out, 1)
    masks = (probs >= thres).type(torch.int64)
    masks = masks[:, 1, :, :, :].contiguous()
    if nms == 1:
        masks = LargestCC_pancreas(masks)
    return masks


def one_hot_encoder(input_tensor, n_classes):
    one_hot = F.one_hot(input_tensor.long(), num_classes=n_classes)
    return one_hot.permute(0, 4, 1, 2, 3).float()


class Trainer(nn.Module):
    def __init__(self, args):
        super(Trainer, self).__init__()
        self.best_performance = 0.0
        self.args = args
        self.eps = 1e-10

        self.clip, _ = clip.load('ViT-B/32', device=args.device)
        prompts = get_prompt_groups(
            args.dataset,
            getattr(args, 'prompt_mode', 'single'),
        )

        self.prompt_maker = PromptMaker(
            args=args,
            prompts=prompts,
            clip_model=self.clip,
            n_ctx=args.n_ctx,
        ).to(args.device)
        for name, param in self.prompt_maker.named_parameters():
            if 'prompt_learner' not in name:
                param.requires_grad_(False)

        self.negative_prompt_maker = None
        self.hard_negative_mode = getattr(args, 'hard_negative_mode', 'hard')
        if self.hard_negative_mode != 'off':
            negative_prompts = get_hard_negative_prompt_groups(args.dataset)
            self.negative_prompt_maker = PromptMaker(
                args=args,
                prompts=negative_prompts,
                clip_model=self.clip,
                n_ctx=args.n_ctx,
            ).to(args.device)
            self.negative_prompt_maker.eval()
            for param in self.negative_prompt_maker.parameters():
                param.requires_grad_(False)

        self.model = MC_Clip_3D(
            args=args,
            n_channels=args.in_channels,
            n_classes=args.num_classes,
        ).to(args.device)
        self.ema_model = copy.deepcopy(self.model).to(args.device)
        for param in self.ema_model.parameters():
            param.requires_grad_(False)
        self.ema_model.eval()

        self.optimizer = torch.optim.SGD([
            {
                'params': self.model.parameters(),
                'lr': args.base_lr,
                'momentum': 0.9,
                'weight_decay': 0.0001,
            },
            {
                'params': self.prompt_maker.parameters(),
                'lr': args.base_lr,
                'momentum': 0.9,
                'weight_decay': 0.0001,
            },
        ])

        self.dice_loss = DiceLoss(args.num_classes)
        self.ce_loss = nn.CrossEntropyLoss()
        self.register_buffer(
            'visual_prototypes',
            torch.zeros(args.num_classes, 512, device=args.device),
        )
        self.register_buffer(
            'prototype_initialized',
            torch.zeros(args.num_classes, dtype=torch.bool, device=args.device),
        )

    def sigmoid_rampup(self, current, rampup_length):
        if rampup_length == 0:
            return 1.0
        current = np.clip(current, 0.0, rampup_length)
        phase = 1.0 - current / rampup_length
        return float(np.exp(-5.0 * phase * phase))

    def get_current_consistency_weight(self, epoch):
        return self.args.consistency * self.sigmoid_rampup(
            epoch, self.args.consistency_rampup)

    def ramp_weight(self, iter_num, start_iter, rampup_iters):
        if iter_num < start_iter:
            return 0.0
        if rampup_iters <= 0:
            return 1.0
        progress = (iter_num - start_iter) / float(rampup_iters)
        return float(np.clip(progress, 0.0, 1.0))

    def update_ema_teacher(self, iter_num):
        ema_decay = getattr(self.args, 'ema_decay', 0.99)
        alpha = min(ema_decay, 1.0 - 1.0 / float(iter_num + 2))
        with torch.no_grad():
            student_state = self.model.state_dict()
            teacher_state = self.ema_model.state_dict()
            for name, teacher_value in teacher_state.items():
                student_value = student_state[name].detach()
                if torch.is_floating_point(teacher_value):
                    teacher_value.mul_(alpha).add_(student_value, alpha=1.0 - alpha)
                else:
                    teacher_value.copy_(student_value)

    def normalize_text_embed(self, txt_embed, device=None, dtype=None):
        if txt_embed.dim() == 3:
            text_proto = txt_embed.squeeze(0)
        else:
            text_proto = txt_embed
        if device is not None or dtype is not None:
            text_proto = text_proto.to(device=device, dtype=dtype)
        return F.normalize(text_proto, dim=-1)

    def downsample_label_to_feat(self, label, target_shape):
        label_low = F.interpolate(
            label.unsqueeze(1).float(),
            size=target_shape,
            mode='nearest',
        )
        return label_low.squeeze(1).long()

    def extract_masked_class_prototypes(self, feats, labels):
        feats_norm = F.normalize(feats, dim=1)
        feat_dim = feats_norm.shape[1]
        batch_proto = torch.zeros(
            self.args.num_classes,
            feat_dim,
            device=feats.device,
            dtype=feats.dtype,
        )
        valid_mask = torch.zeros(
            self.args.num_classes,
            device=feats.device,
            dtype=torch.bool,
        )
        for cls in range(self.args.num_classes):
            cls_mask = (labels == cls).unsqueeze(1).float()
            cls_count = cls_mask.sum()
            if cls_count.item() <= 0:
                continue
            cls_proto = (feats_norm * cls_mask).sum(dim=(0, 2, 3, 4))
            cls_proto = cls_proto / cls_count.clamp_min(self.eps)
            batch_proto[cls] = F.normalize(cls_proto, dim=0)
            valid_mask[cls] = True
        return batch_proto, valid_mask

    @torch.no_grad()
    def update_prototype_bank(self, batch_proto, valid_mask):
        momentum = getattr(self.args, 'rtcl_proto_momentum', 0.9)
        for cls in range(batch_proto.shape[0]):
            if not valid_mask[cls]:
                continue
            cls_proto = F.normalize(batch_proto[cls], dim=0)
            if not self.prototype_initialized[cls]:
                self.visual_prototypes[cls].copy_(cls_proto)
                self.prototype_initialized[cls] = True
            else:
                updated = momentum * self.visual_prototypes[cls] + (1.0 - momentum) * cls_proto
                self.visual_prototypes[cls].copy_(F.normalize(updated, dim=0))

    def build_fused_prototypes(self, txt_embed):
        text_proto = self.normalize_text_embed(
            txt_embed,
            device=self.visual_prototypes.device,
            dtype=self.visual_prototypes.dtype,
        )
        visual_proto = F.normalize(self.visual_prototypes, dim=-1)
        init_mask = self.prototype_initialized.unsqueeze(1)
        visual_proto = torch.where(init_mask, visual_proto, text_proto)
        alpha = getattr(self.args, 'rtcl_text_alpha', 0.5)
        return F.normalize(alpha * text_proto + (1.0 - alpha) * visual_proto, dim=-1)

    def extract_prob_weighted_class_features(self, feats, prob):
        prob_low = F.interpolate(
            prob,
            size=feats.shape[-3:],
            mode='trilinear',
            align_corners=False,
        )
        feats_norm = F.normalize(feats, dim=1)
        class_feats = torch.einsum('bcdhw,bfdhw->bcf', prob_low, feats_norm)
        normalizer = prob_low.sum(dim=(-3, -2, -1)).unsqueeze(-1).clamp_min(self.eps)
        return F.normalize(class_feats / normalizer, dim=-1)

    def compute_rt_cl_loss(self, class_feats, fused_proto):
        class_feats = F.normalize(class_feats, dim=-1)
        fused_proto = F.normalize(fused_proto, dim=-1)
        temperature = max(float(getattr(self.args, 'rtcl_temperature', 0.2)), self.eps)
        logits = torch.einsum('bcf,kf->bck', class_feats, fused_proto) / temperature
        bsz, n_classes, _ = logits.shape
        targets = torch.arange(n_classes, device=logits.device).view(1, n_classes)
        targets = targets.repeat(bsz, 1).reshape(-1)
        loss_map = F.cross_entropy(
            logits.reshape(bsz * n_classes, n_classes),
            targets,
            reduction='none',
        ).reshape(bsz, n_classes)
        weights = torch.full(
            (n_classes,),
            getattr(self.args, 'rtcl_fg_weight', 2.0),
            device=loss_map.device,
            dtype=loss_map.dtype,
        )
        weights[0] = getattr(self.args, 'rtcl_bg_weight', 0.25)
        loss = (loss_map * weights.unsqueeze(0)).sum()
        loss = loss / (bsz * weights.sum()).clamp_min(self.eps)

        with torch.no_grad():
            pos_cos = torch.sum(class_feats * fused_proto.unsqueeze(0), dim=-1)
            fg_cos = pos_cos[:, 1:].mean() if n_classes > 1 else pos_cos.sum() * 0.0
            diagnostics = {
                'rtcl_bg_cosine': pos_cos[:, 0].mean(),
                'rtcl_fg_cosine': fg_cos,
            }
        return loss, diagnostics

    def build_rt_cl_loss(self, feats_1, feats_2, prob_1, prob_2, label_batch, txt_embed):
        labeled_bs = self.args.labeled_bs
        label_low_1 = self.downsample_label_to_feat(
            label_batch[:labeled_bs],
            feats_1.shape[-3:],
        )
        label_low_2 = self.downsample_label_to_feat(
            label_batch[:labeled_bs],
            feats_2.shape[-3:],
        )
        proto_1, valid_1 = self.extract_masked_class_prototypes(
            feats_1[:labeled_bs].detach(),
            label_low_1,
        )
        proto_2, valid_2 = self.extract_masked_class_prototypes(
            feats_2[:labeled_bs].detach(),
            label_low_2,
        )
        valid = valid_1 | valid_2
        batch_proto = torch.where(valid_1.unsqueeze(1), proto_1, proto_2)
        both_valid = valid_1 & valid_2
        if both_valid.any():
            batch_proto[both_valid] = F.normalize(
                0.5 * proto_1[both_valid] + 0.5 * proto_2[both_valid],
                dim=-1,
            )
        self.update_prototype_bank(batch_proto, valid)

        fused_proto = self.build_fused_prototypes(txt_embed)
        class_feats_1 = self.extract_prob_weighted_class_features(feats_1, prob_1)
        class_feats_2 = self.extract_prob_weighted_class_features(feats_2, prob_2)
        loss_1, diag_1 = self.compute_rt_cl_loss(class_feats_1, fused_proto)
        loss_2, diag_2 = self.compute_rt_cl_loss(class_feats_2, fused_proto)
        diagnostics = {
            'rtcl_loss_1': loss_1.detach(),
            'rtcl_loss_2': loss_2.detach(),
            'rtcl_bg_cosine': 0.5 * (diag_1['rtcl_bg_cosine'] + diag_2['rtcl_bg_cosine']),
            'rtcl_fg_cosine': 0.5 * (diag_1['rtcl_fg_cosine'] + diag_2['rtcl_fg_cosine']),
        }
        return loss_1 + loss_2, diagnostics

    def class_text_alignment(self, feats, prob, txt_embed):
        class_feats = self.extract_prob_weighted_class_features(feats, prob)
        text_proto = self.normalize_text_embed(
            txt_embed,
            device=class_feats.device,
            dtype=class_feats.dtype,
        )
        score = torch.sum(class_feats * text_proto.unsqueeze(0), dim=-1)
        return ((score + 1.0) * 0.5).clamp(0.0, 1.0)

    def gather_text_score(self, class_text_score, pseudo):
        bsz = pseudo.shape[0]
        gathered = torch.gather(class_text_score, 1, pseudo.reshape(bsz, -1))
        return gathered.reshape_as(pseudo).clamp(0.0, 1.0)

    def hard_negative_margin_map(self, feats, txt_embed, negative_txt_embed, target_shape):
        if negative_txt_embed is None or negative_txt_embed.numel() == 0:
            return None
        text_proto = self.normalize_text_embed(
            txt_embed,
            device=feats.device,
            dtype=feats.dtype,
        )
        if text_proto.shape[0] <= 1:
            return None
        fg_proto = F.normalize(text_proto[1], dim=0)
        negative_proto = F.normalize(
            negative_txt_embed.to(device=feats.device, dtype=feats.dtype),
            dim=-1,
        )
        feats_norm = F.normalize(feats, dim=1)
        fg_sim = torch.einsum('bfdhw,f->bdhw', feats_norm, fg_proto)
        neg_sim = torch.einsum('bfdhw,nf->bndhw', feats_norm, negative_proto).max(dim=1)[0]
        margin_low = fg_sim - neg_sim
        margin = F.interpolate(
            margin_low.unsqueeze(1),
            size=target_shape,
            mode='trilinear',
            align_corners=False,
        ).squeeze(1)
        return margin

    def cap_background_mask(self, pseudo, valid_mask, teacher_fg_prob):
        fg_valid = (pseudo > 0) & valid_mask
        bg_candidate = (pseudo == 0) & valid_mask
        bg_keep = torch.zeros_like(valid_mask, dtype=torch.bool)

        bg_candidate_count = int(bg_candidate.sum().item())
        if bg_candidate_count == 0:
            return fg_valid, bg_keep

        fg_valid_count = int(fg_valid.sum().item())
        if fg_valid_count > 0:
            keep_count = int(getattr(self.args, 'tur_bg_to_fg_ratio', 3.0) * fg_valid_count)
        else:
            keep_count = int(getattr(self.args, 'tur_bg_fallback_ratio', 0.01) * pseudo.numel())
        keep_count = max(0, min(keep_count, bg_candidate_count))
        if keep_count == 0:
            return fg_valid, bg_keep

        bg_scores = teacher_fg_prob[bg_candidate]
        selected = torch.topk(bg_scores, k=keep_count, largest=True).indices
        candidate_flat = bg_candidate.reshape(-1).nonzero(as_tuple=False).squeeze(1)
        selected_flat = candidate_flat[selected]
        bg_keep_flat = bg_keep.reshape(-1)
        bg_keep_flat[selected_flat] = True
        return fg_valid | bg_keep, bg_keep

    def build_tur_soft_pseudo(self, volume_batch, txt_embed, negative_txt_embed, logits_1, logits_2, feats_1, feats_2):
        with torch.no_grad():
            self.ema_model.eval()
            teacher_outputs, _ = self.ema_model(volume_batch, txt_embed.detach())
            teacher_logits_1 = teacher_outputs[0][self.args.labeled_bs:]
            teacher_logits_2 = teacher_outputs[1][self.args.labeled_bs:]
            temperature = max(float(getattr(self.args, 'soft_pseudo_temperature', 1.0)), self.eps)
            teacher_prob_1 = F.softmax(teacher_logits_1 / temperature, dim=1)
            teacher_prob_2 = F.softmax(teacher_logits_2 / temperature, dim=1)
            soft_target = (teacher_prob_1 + teacher_prob_2) * 0.5
            soft_target = soft_target / soft_target.sum(dim=1, keepdim=True).clamp_min(self.eps)

            confidence, pseudo = torch.max(soft_target, dim=1)
            entropy = -torch.sum(
                soft_target * torch.log(soft_target.clamp_min(self.eps)),
                dim=1,
            )
            if soft_target.shape[1] > 1:
                entropy = entropy / float(np.log(soft_target.shape[1]))
            else:
                entropy = torch.zeros_like(entropy)
            entropy = entropy.clamp(0.0, 1.0)

            prob_1 = F.softmax(logits_1[self.args.labeled_bs:].detach(), dim=1)
            prob_2 = F.softmax(logits_2[self.args.labeled_bs:].detach(), dim=1)
            disagreement = torch.mean(torch.abs(prob_1 - prob_2), dim=1).clamp(0.0, 1.0)

            text_score_1 = self.class_text_alignment(
                feats_1[self.args.labeled_bs:].detach(),
                soft_target,
                txt_embed.detach(),
            )
            text_score_2 = self.class_text_alignment(
                feats_2[self.args.labeled_bs:].detach(),
                soft_target,
                txt_embed.detach(),
            )
            text_score = self.gather_text_score(0.5 * (text_score_1 + text_score_2), pseudo)

            if soft_target.shape[1] > 1:
                teacher_fg_prob = soft_target[:, 1:, ...].sum(dim=1).clamp(0.0, 1.0)
            else:
                teacher_fg_prob = torch.zeros_like(confidence)

            reliability_mode = getattr(self.args, 'tur_reliability_mode', 'auto')
            hard_negative_mode = getattr(self.args, 'hard_negative_mode', 'off')
            use_text_score = reliability_mode in ('auto', 'confidence_text', 'confidence_text_hn')
            use_hard_negative = reliability_mode in ('auto', 'confidence_hn', 'confidence_text_hn')
            if hard_negative_mode == 'off':
                use_hard_negative = False
            margin_thresh = getattr(self.args, 'hard_negative_margin', 0.0)
            semantic_margin = torch.zeros_like(confidence)
            margin_score = torch.ones_like(confidence)
            if use_hard_negative:
                margin_1 = self.hard_negative_margin_map(
                    feats_1[self.args.labeled_bs:].detach(),
                    txt_embed.detach(),
                    negative_txt_embed,
                    confidence.shape[-3:],
                )
                margin_2 = self.hard_negative_margin_map(
                    feats_2[self.args.labeled_bs:].detach(),
                    txt_embed.detach(),
                    negative_txt_embed,
                    confidence.shape[-3:],
                )
                if margin_1 is not None and margin_2 is not None:
                    semantic_margin = 0.5 * (margin_1 + margin_2)
                    margin_score = torch.sigmoid((semantic_margin - margin_thresh) / 0.1).clamp(0.0, 1.0)

            if reliability_mode == 'auto':
                use_legacy_hard_formula = hard_negative_mode == 'hard'
            else:
                use_legacy_hard_formula = False
            if use_text_score:
                reliability_base = (confidence * text_score).clamp(0.0, 1.0)
            else:
                reliability_base = confidence.clamp(0.0, 1.0)
            if use_hard_negative and hard_negative_mode == 'hard':
                fg_conf_thresh = getattr(self.args, 'hard_negative_fg_conf_thresh', 0.60)
                bg_conf_thresh = getattr(self.args, 'hard_negative_bg_conf_thresh', 0.80)
                fg_valid = (
                    (pseudo > 0)
                    & (confidence >= fg_conf_thresh)
                    & (semantic_margin >= margin_thresh)
                )
                bg_valid = (pseudo == 0) & (confidence >= bg_conf_thresh)
                valid_mask = fg_valid | bg_valid
                if use_legacy_hard_formula:
                    reliability_raw = confidence.clamp(0.0, 1.0)
                else:
                    reliability_raw = reliability_base
            else:
                if use_hard_negative and hard_negative_mode == 'soft':
                    reliability_raw = (
                        reliability_base
                        * (0.5 + 0.5 * margin_score)
                    ).clamp(0.0, 1.0)
                else:
                    reliability_raw = reliability_base
                fg_conf_thresh = getattr(self.args, 'tur_fg_conf_thresh', 0.50)
                bg_conf_thresh = getattr(self.args, 'tur_bg_conf_thresh', 0.70)
                conf_thresh = torch.where(
                    pseudo > 0,
                    torch.full_like(confidence, fg_conf_thresh),
                    torch.full_like(confidence, bg_conf_thresh),
                )
                reliability_thresh = getattr(self.args, 'tur_reliability_thresh', 0.0)
                valid_mask = (confidence >= conf_thresh) & (reliability_raw >= reliability_thresh)

            capped_valid_mask, bg_keep_mask = self.cap_background_mask(
                pseudo,
                valid_mask,
                teacher_fg_prob,
            )
            reliability = reliability_raw * capped_valid_mask.float()
            ce_weight = reliability * torch.where(
                pseudo > 0,
                torch.full_like(reliability, getattr(self.args, 'tur_fg_ce_weight', 1.0)),
                torch.full_like(reliability, getattr(self.args, 'tur_bg_ce_weight', 0.1)),
            )

        return {
            'soft_target': soft_target.detach(),
            'pseudo': pseudo.detach(),
            'confidence': confidence.detach(),
            'entropy': entropy.detach(),
            'disagreement': disagreement.detach(),
            'text_score': text_score.detach(),
            'semantic_margin': semantic_margin.detach(),
            'semantic_margin_score': margin_score.detach(),
            'teacher_fg_prob': teacher_fg_prob.detach(),
            'reliability_raw': reliability_raw.detach(),
            'reliability': reliability.detach(),
            'valid_mask': capped_valid_mask.detach(),
            'bg_keep_mask': bg_keep_mask.detach(),
            'ce_weight': ce_weight.detach(),
        }

    def build_plain_soft_pseudo(self, volume_batch, txt_embed):
        with torch.no_grad():
            self.ema_model.eval()
            teacher_outputs, _ = self.ema_model(volume_batch, txt_embed.detach())
            teacher_logits_1 = teacher_outputs[0][self.args.labeled_bs:]
            teacher_logits_2 = teacher_outputs[1][self.args.labeled_bs:]
            temperature = max(float(getattr(self.args, 'soft_pseudo_temperature', 1.0)), self.eps)
            teacher_prob_1 = F.softmax(teacher_logits_1 / temperature, dim=1)
            teacher_prob_2 = F.softmax(teacher_logits_2 / temperature, dim=1)
            soft_target = (teacher_prob_1 + teacher_prob_2) * 0.5
            soft_target = soft_target / soft_target.sum(dim=1, keepdim=True).clamp_min(self.eps)

            confidence, pseudo = torch.max(soft_target, dim=1)
            entropy = -torch.sum(
                soft_target * torch.log(soft_target.clamp_min(self.eps)),
                dim=1,
            )
            if soft_target.shape[1] > 1:
                entropy = entropy / float(np.log(soft_target.shape[1]))
            else:
                entropy = torch.zeros_like(entropy)
            entropy = entropy.clamp(0.0, 1.0)

            if soft_target.shape[1] > 1:
                teacher_fg_prob = soft_target[:, 1:, ...].sum(dim=1).clamp(0.0, 1.0)
            else:
                teacher_fg_prob = torch.zeros_like(confidence)

            zeros = torch.zeros_like(confidence)
            ones = torch.ones_like(confidence)
            bool_zeros = torch.zeros_like(confidence, dtype=torch.bool)

        return {
            'soft_target': soft_target.detach(),
            'pseudo': pseudo.detach(),
            'confidence': confidence.detach(),
            'entropy': entropy.detach(),
            'disagreement': zeros.detach(),
            'text_score': ones.detach(),
            'semantic_margin': zeros.detach(),
            'semantic_margin_score': ones.detach(),
            'teacher_fg_prob': teacher_fg_prob.detach(),
            'reliability_raw': zeros.detach(),
            'reliability': zeros.detach(),
            'valid_mask': bool_zeros.detach(),
            'bg_keep_mask': bool_zeros.detach(),
            'ce_weight': zeros.detach(),
        }

    def soft_cross_entropy_loss(self, logits, soft_target, weight_map=None):
        soft_target = soft_target.to(device=logits.device, dtype=logits.dtype)
        log_prob = F.log_softmax(logits, dim=1)
        ce_map = -torch.sum(soft_target * log_prob, dim=1)
        if weight_map is None:
            return ce_map.mean()
        weight_map = weight_map.to(device=logits.device, dtype=logits.dtype)
        if weight_map.sum().item() <= 0:
            return logits.sum() * 0.0
        return (ce_map * weight_map).sum() / weight_map.sum().clamp_min(self.eps)

    def soft_dice_consistency_loss(self, logits, soft_target, weight_map=None):
        prob = F.softmax(logits, dim=1)
        soft_target = soft_target.to(device=logits.device, dtype=logits.dtype)
        if weight_map is None:
            weight = torch.ones_like(prob[:, :1])
        else:
            if weight_map.sum().item() <= 0:
                return logits.sum() * 0.0
            weight = weight_map.to(device=logits.device, dtype=logits.dtype).unsqueeze(1)
        dims = (0, 2, 3, 4)
        intersect = torch.sum(prob * soft_target * weight, dim=dims)
        pred_sum = torch.sum(prob * prob * weight, dim=dims)
        target_sum = torch.sum(soft_target * soft_target * weight, dim=dims)
        dice = (2.0 * intersect + self.eps) / (pred_sum + target_sum + self.eps)
        return torch.mean(1.0 - dice)

    def soft_foreground_dice_loss(self, logits, soft_target, weight_map=None):
        prob = F.softmax(logits, dim=1)
        if prob.shape[1] <= 1:
            return logits.sum() * 0.0
        fg_prob = prob[:, 1:, ...].sum(dim=1).clamp(0.0, 1.0)
        fg_target = soft_target[:, 1:, ...].sum(dim=1).clamp(0.0, 1.0)
        if weight_map is None:
            weight = torch.ones_like(fg_prob)
        else:
            weight = weight_map.to(device=logits.device, dtype=logits.dtype)
        if (fg_target * weight).sum().item() <= 0:
            return logits.sum() * 0.0
        intersect = torch.sum(fg_prob * fg_target * weight)
        pred_sum = torch.sum(fg_prob * fg_prob * weight)
        target_sum = torch.sum(fg_target * fg_target * weight)
        dice = (2.0 * intersect + self.eps) / (pred_sum + target_sum + self.eps)
        return 1.0 - dice

    def build_tur_consistency_loss(self, logits_1, logits_2, tur_values):
        logits_1_unlab = logits_1[self.args.labeled_bs:]
        logits_2_unlab = logits_2[self.args.labeled_bs:]
        soft_target = tur_values['soft_target']
        ce_weight = tur_values['ce_weight']
        reliability = tur_values['reliability']
        dice_weight = getattr(self.args, 'tur_dice_weight', 1.0)

        loss_1 = (
            self.soft_cross_entropy_loss(logits_1_unlab, soft_target, ce_weight)
            + dice_weight * self.soft_foreground_dice_loss(logits_1_unlab, soft_target, reliability)
        )
        loss_2 = (
            self.soft_cross_entropy_loss(logits_2_unlab, soft_target, ce_weight)
            + dice_weight * self.soft_foreground_dice_loss(logits_2_unlab, soft_target, reliability)
        )
        return loss_1 + loss_2, loss_1.detach(), loss_2.detach()

    def build_reliable_dca_loss(self, volume_batch, label_batch, txt_embed, tur_values, weak_decoder=None):
        labeled_volume = volume_batch[:self.args.labeled_bs]
        unlabeled_volume = volume_batch[self.args.labeled_bs:]
        labeled_label = label_batch[:self.args.labeled_bs]
        soft_target = tur_values['soft_target']
        pseudo = tur_values['pseudo']

        mixed_bs = min(
            labeled_volume.shape[0],
            unlabeled_volume.shape[0],
            soft_target.shape[0],
        )
        zero = volume_batch.sum() * 0.0
        if mixed_bs <= 0:
            return {
                'loss': zero,
                'loss_1': zero,
                'loss_2': zero,
                'active': False,
                'mix_ratio': 0.0,
                'reliable_fg_ratio': 0.0,
                'selected_head': 0,
                'update_mode': getattr(self.args, 'dca_update_mode', 'both'),
            }

        labeled_volume = labeled_volume[:mixed_bs]
        unlabeled_volume = unlabeled_volume[:mixed_bs]
        labeled_label = labeled_label[:mixed_bs]
        soft_target = soft_target[:mixed_bs]
        pseudo = pseudo[:mixed_bs]

        plain_fg = (pseudo > 0).float()
        plain_fg_ratio = plain_fg.mean().item()
        min_fg_ratio = getattr(self.args, 'tur_dca_min_fg_ratio', 1e-5)
        if plain_fg_ratio <= min_fg_ratio:
            return {
                'loss': zero,
                'loss_1': zero,
                'loss_2': zero,
                'active': False,
                'mix_ratio': 0.0,
                'reliable_fg_ratio': plain_fg_ratio,
                'selected_head': 0,
                'update_mode': getattr(self.args, 'dca_update_mode', 'both'),
            }

        labeled_one_hot = one_hot_encoder(labeled_label, self.args.num_classes)
        labeled_fg = (labeled_label > 0).float().unsqueeze(1)
        plain_fg_1c = plain_fg.unsqueeze(1)

        lab_mixed_image = labeled_volume * labeled_fg + unlabeled_volume * (1.0 - labeled_fg)
        lab_mixed_target = labeled_one_hot * labeled_fg + soft_target * (1.0 - labeled_fg)
        lab_mixed_weight = torch.ones_like(labeled_fg.squeeze(1))

        unlab_mixed_image = unlabeled_volume * plain_fg_1c + labeled_volume * (1.0 - plain_fg_1c)
        unlab_mixed_target = soft_target * plain_fg_1c + labeled_one_hot * (1.0 - plain_fg_1c)
        unlab_mixed_weight = torch.ones_like(plain_fg)

        mixed_image = torch.cat([lab_mixed_image, unlab_mixed_image], dim=0)
        mixed_target = torch.cat([lab_mixed_target, unlab_mixed_target], dim=0).detach()
        mixed_weight = torch.cat([lab_mixed_weight, unlab_mixed_weight], dim=0).detach()

        mixed_outputs, _ = self.model(mixed_image, txt_embed)
        mixed_logits_1, mixed_logits_2 = mixed_outputs[0], mixed_outputs[1]
        loss_1 = (
            self.soft_cross_entropy_loss(mixed_logits_1, mixed_target, mixed_weight)
            + self.soft_dice_consistency_loss(mixed_logits_1, mixed_target, mixed_weight)
        )
        loss_2 = (
            self.soft_cross_entropy_loss(mixed_logits_2, mixed_target, mixed_weight)
            + self.soft_dice_consistency_loss(mixed_logits_2, mixed_target, mixed_weight)
        )

        update_mode = getattr(self.args, 'dca_update_mode', 'both')
        selected_head = 0
        if update_mode == 'weak':
            selected_head = 1 if weak_decoder == 1 else 2
            loss = loss_1 if selected_head == 1 else loss_2
        else:
            loss = loss_1 + loss_2

        return {
            'loss': loss,
            'loss_1': loss_1.detach(),
            'loss_2': loss_2.detach(),
            'active': True,
            'mix_ratio': plain_fg_ratio,
            'reliable_fg_ratio': plain_fg_ratio,
            'selected_head': selected_head,
            'update_mode': update_mode,
        }

    def log_semantic_diagnostics(self, iter_num, rtcl_values, tur_values, dca_values):
        with torch.no_grad():
            valid = tur_values['valid_mask'].float()
            fg_mask = (tur_values['pseudo'] > 0).float()
            bg_mask = (tur_values['pseudo'] == 0).float()
            fg_valid = (valid * fg_mask).sum() / fg_mask.sum().clamp_min(self.eps)
            bg_valid = (valid * bg_mask).sum() / bg_mask.sum().clamp_min(self.eps)
            logging.info('Semantic reliability diagnostic iteration %d : '
                         '  rtcl_loss_1 : %f'
                         '  rtcl_loss_2 : %f'
                         '  rtcl_fg_cosine : %f'
                         '  rtcl_bg_cosine : %f'
                         '  reliability_mean : %f'
                         '  reliability_raw_mean : %f'
                         '  valid_ratio : %f'
                         '  fg_valid_ratio : %f'
                         '  bg_valid_ratio : %f'
                         '  confidence_mean : %f'
                         '  entropy_mean : %f'
                         '  disagreement_mean : %f'
                         '  text_score_mean : %f'
                         '  semantic_margin_mean : %f'
                         '  semantic_margin_score_mean : %f'
                         '  hard_negative_mode : %s'
                         '  tur_reliability_mode : %s'
                         '  teacher_fg_prob_mean : %f'
                         '  pseudo_fg_ratio : %f'
                         '  dca_active : %s'
                         '  dca_update_mode : %s'
                         '  dca_selected_head : %d'
                         '  dca_mix_ratio : %f'
                         '  dca_loss_1 : %f'
                         '  dca_loss_2 : %f'
                         % (
                             iter_num,
                             rtcl_values['rtcl_loss_1'].item(),
                             rtcl_values['rtcl_loss_2'].item(),
                             rtcl_values['rtcl_fg_cosine'].item(),
                             rtcl_values['rtcl_bg_cosine'].item(),
                             tur_values['reliability'].mean().item(),
                             tur_values['reliability_raw'].mean().item(),
                             valid.mean().item(),
                             fg_valid.item(),
                             bg_valid.item(),
                             tur_values['confidence'].mean().item(),
                             tur_values['entropy'].mean().item(),
                             tur_values['disagreement'].mean().item(),
                             tur_values['text_score'].mean().item(),
                             tur_values['semantic_margin'].mean().item(),
                             tur_values['semantic_margin_score'].mean().item(),
                             getattr(self.args, 'hard_negative_mode', 'off'),
                             getattr(self.args, 'tur_reliability_mode', 'auto'),
                             tur_values['teacher_fg_prob'].mean().item(),
                             fg_mask.mean().item(),
                             dca_values['active'],
                             dca_values.get('update_mode', getattr(self.args, 'dca_update_mode', 'both')),
                             dca_values.get('selected_head', 0),
                             dca_values['mix_ratio'],
                             dca_values.get('loss_1', torch.as_tensor(0.0, device=valid.device)).item(),
                             dca_values.get('loss_2', torch.as_tensor(0.0, device=valid.device)).item(),
                         ))

    def train(self, volume_batch, label_batch, iter_num):
        txt_embed = self.prompt_maker().unsqueeze(0).float()
        negative_txt_embed = None
        if self.negative_prompt_maker is not None:
            with torch.no_grad():
                self.negative_prompt_maker.eval()
                negative_txt_embed = self.negative_prompt_maker().float()
        outputs, feats = self.model(volume_batch, txt_embed)
        outputs_1, outputs_2 = outputs[0], outputs[1]
        feats_1, feats_2 = feats[0], feats[1]

        prob_1 = F.softmax(outputs_1, dim=1)
        prob_2 = F.softmax(outputs_2, dim=1)

        sup_loss_1 = (
            self.ce_loss(outputs_1[:self.args.labeled_bs], label_batch[:self.args.labeled_bs])
            + self.dice_loss(prob_1[:self.args.labeled_bs], label_batch[:self.args.labeled_bs])
        )
        sup_loss_2 = (
            self.ce_loss(outputs_2[:self.args.labeled_bs], label_batch[:self.args.labeled_bs])
            + self.dice_loss(prob_2[:self.args.labeled_bs], label_batch[:self.args.labeled_bs])
        )
        sup_loss = sup_loss_1 + sup_loss_2

        rtcl_loss, rtcl_values = self.build_rt_cl_loss(
            feats_1,
            feats_2,
            prob_1.detach(),
            prob_2.detach(),
            label_batch,
            txt_embed,
        )

        consistency_weight = self.get_current_consistency_weight(iter_num // 150)
        rtcl_weight = getattr(self.args, 'rtcl_weight', 0.1)
        tur_weight = getattr(self.args, 'tur_weight', 1.0)
        if tur_weight > 0:
            tur_values = self.build_tur_soft_pseudo(
                volume_batch,
                txt_embed,
                negative_txt_embed,
                outputs_1,
                outputs_2,
                feats_1,
                feats_2,
            )
            tur_cons_loss, tur_cons_1, tur_cons_2 = self.build_tur_consistency_loss(
                outputs_1,
                outputs_2,
                tur_values,
            )
        else:
            tur_values = self.build_plain_soft_pseudo(volume_batch, txt_embed)
            tur_cons_loss = loss_zero = sup_loss * 0.0
            tur_cons_1 = loss_zero.detach()
            tur_cons_2 = loss_zero.detach()
        loss = sup_loss + rtcl_weight * rtcl_loss + consistency_weight * tur_weight * tur_cons_loss

        dca_values = {
            'loss': loss * 0.0,
            'loss_1': loss * 0.0,
            'loss_2': loss * 0.0,
            'active': False,
            'mix_ratio': 0.0,
            'reliable_fg_ratio': 0.0,
            'selected_head': 0,
            'update_mode': getattr(self.args, 'dca_update_mode', 'both'),
        }
        if getattr(self.args, 'dca_ramp_mode', 'linear') == 'none':
            dca_ramp = 1.0 if iter_num > getattr(self.args, 'mixed_iterations', 10000) else 0.0
        else:
            dca_ramp = self.ramp_weight(
                iter_num,
                getattr(self.args, 'mixed_iterations', 10000),
                getattr(self.args, 'tur_dca_rampup_iters', 1000),
            )
        if iter_num > getattr(self.args, 'mixed_iterations', 10000) and dca_ramp > 0:
            weak_decoder = 1 if sup_loss_1.detach() >= sup_loss_2.detach() else 2
            dca_values = self.build_reliable_dca_loss(
                volume_batch,
                label_batch,
                txt_embed,
                tur_values,
                weak_decoder=weak_decoder,
            )
            loss = loss + dca_ramp * getattr(self.args, 'tur_dca_weight', 1.0) * dca_values['loss']

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.update_ema_teacher(iter_num)

        lr_ = self.args.base_lr * (1.0 - iter_num / self.args.max_iterations)
        lr_ = max(lr_, 0.0)
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr_

        log_interval = getattr(self.args, 'semantic_log_interval', 100)
        if log_interval > 0 and iter_num % log_interval == 0:
            self.log_semantic_diagnostics(iter_num, rtcl_values, tur_values, dca_values)

        logging.info('iteration %d : '
                     '  loss : %f'
                     '  sup_loss : %f'
                     '  rtcl_loss : %f'
                     '  tur_cons_loss : %f'
                     '  tur_cons_1 : %f'
                     '  tur_cons_2 : %f'
                     '  dca_loss : %f'
                     '  dca_loss_1 : %f'
                     '  dca_loss_2 : %f'
                     '  dca_selected_head : %d'
                     '  dca_ramp : %f'
                     '  lr_ : %10f'
                     '  consistency_weight : %10f'
                     % (
                         iter_num,
                         loss.detach().item(),
                         sup_loss.detach().item(),
                         (rtcl_weight * rtcl_loss).detach().item(),
                         (consistency_weight * tur_weight * tur_cons_loss).detach().item(),
                         tur_cons_1.item(),
                         tur_cons_2.item(),
                         (dca_ramp * getattr(self.args, 'tur_dca_weight', 1.0) * dca_values['loss']).detach().item(),
                         dca_values['loss_1'].item(),
                         dca_values['loss_2'].item(),
                         dca_values['selected_head'],
                         dca_ramp,
                         lr_,
                         consistency_weight,
                     ))

    def test(self, snapshot_path, iter_num):
        self.model.eval()
        self.ema_model.eval()
        self.prompt_maker.eval()

        eval_model = self.ema_model
        dice, hd95 = test_calculate_metric(
            self.args,
            eval_model,
            self.prompt_maker,
            val=True,
        )
        if dice > self.best_performance:
            self.best_performance = dice
            save_best = os.path.join(snapshot_path, 'Model_iter_' + str(iter_num) + '.pth')
            checkpoint = {
                'model_dict': eval_model.state_dict(),
                'prompt_dict': self.prompt_maker.prompt_learner.state_dict(),
                'prompt_mode': getattr(self.args, 'prompt_mode', 'single'),
                'hard_negative_mode': getattr(self.args, 'hard_negative_mode', 'off'),
                'tur_reliability_mode': getattr(self.args, 'tur_reliability_mode', 'auto'),
                'ema_model_dict': self.ema_model.state_dict(),
                'student_model_dict': self.model.state_dict(),
                'visual_prototypes': self.visual_prototypes.detach().cpu(),
                'prototype_initialized': self.prototype_initialized.detach().cpu(),
                'eval_model': 'ema_teacher',
                'method': getattr(self.args, 'method', 'ema_soft_fg_rtcl_turdca'),
            }
            torch.save(checkpoint, save_best)

        self.model.train()
        self.ema_model.eval()
        self.prompt_maker.train()
        logging.info('iteration %d : '
                     '  mean_dice : %f '
                     '  mean_hd95 : %f '
                     '  eval_model : %s'
                     % (iter_num, dice, hd95, 'ema_teacher'))
