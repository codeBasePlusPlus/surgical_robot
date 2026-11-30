"""Goal-conditioned off-policy actor-critic agent (implemented from scratch).

One class covers every learning agent in the project; flags switch components on and off so that
the ablations differ in exactly one ingredient at a time:

  algo='ddpg'  Lillicrap et al. (2016): single critic, actor updated every step, no target smoothing.
  algo='td3'   Fujimoto et al. (2018): twin critics with clipped double-Q targets, target-policy
               smoothing noise, and delayed actor/target updates.
  use_her      Hindsight Experience Replay, 'future' strategy (Andrychowicz et al., 2017).
  demo_buffer  Scripted-expert demonstrations kept in a separate HER buffer and mixed into every
               mini-batch (Vecerik et al., 2017; Nair et al., 2018).
  qfilter_bc   Behaviour-cloning loss on demo samples, applied only where the critic rates the demo
               action above the actor's action: the "Q-filter" of Nair et al. (2018). The BC term
               switches itself off wherever the agent already beats the expert.

Critic target (all variants):
    y = r + gamma * Q'(s', g, a'),   a' = mu'(s', g) [+ clipped noise for TD3]
    with Q' = min(Q1', Q2') for TD3, clipped to the feasible return range [-1/(1-gamma), 0].
Actor loss:
    L_mu = -mean Q1(s, g, mu(s,g)) + lambda_a * mean(mu^2)
           [+ lambda_bc * sum_demo 1{Q1(s,g,a_demo) > Q1(s,g,mu)} * ||mu(s,g) - a_demo||^2 / N_demo]
"""
import copy

import numpy as np
import torch
import torch.nn.functional as F

from surgrl.networks import Actor, Critic
from surgrl.normalizer import Normalizer


class GoalActorCritic:
    def __init__(self, dims, algo='td3', gamma=0.98, lr_actor=1e-3, lr_critic=1e-3, tau=0.005,
                 policy_delay=2, target_noise=0.2, noise_clip=0.5, action_l2=1.0,
                 lambda_bc=8.0, qfilter_bc=False, bc_mode='qfilter', alpha_bc=2.5,
                 hidden=(256, 256, 256), device='cpu'):
        assert algo in ('ddpg', 'td3')
        self.bc_mode, self.alpha_bc = bc_mode, alpha_bc
        self.residual_beta, self.base_actor, self.res_l2 = 0.0, None, 1.0
        self.dims, self.algo, self.gamma, self.tau = dims, algo, gamma, tau
        self.policy_delay = policy_delay if algo == 'td3' else 1
        self.target_noise, self.noise_clip, self.action_l2 = target_noise, noise_clip, action_l2
        self.lambda_bc, self.qfilter_bc = lambda_bc, qfilter_bc
        self.device = torch.device(device)
        o, g, a = dims['obs'], dims['goal'], dims['act']
        self.actor = Actor(o, g, a, hidden).to(self.device)
        self.critic = Critic(o, g, a, hidden).to(self.device)
        self.actor_targ = copy.deepcopy(self.actor)
        self.critic_targ = copy.deepcopy(self.critic)
        for net in (self.actor_targ, self.critic_targ):
            for prm in net.parameters():
                prm.requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)
        self.o_norm, self.g_norm = Normalizer(o), Normalizer(g)
        self.clip_return = 1.0 / (1.0 - gamma)  # sparse rewards in {-1, 0}: returns lie in [-1/(1-gamma), 0]
        self.n_updates = 0

    # ------------------------------------------------------------------ acting
    def _input(self, obs, goal):
        """Normalise and concatenate observation and goal into one network input."""
        if isinstance(obs, torch.Tensor):
            return torch.cat([self.o_norm.normalize(obs), self.g_norm.normalize(goal)], dim=-1)
        x = np.concatenate([self.o_norm.normalize(obs), self.g_norm.normalize(goal)], axis=-1)
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    def _policy(self, x, target=False):
        """The executed policy. Normal mode: mu(s,g). Residual mode (Silver et al., 2018; Johannink et al., 2019):
        clip(pi_base(s,g) + beta * r(s,g), -1, 1), with pi_base the frozen warm-up (BC) policy and r the RL actor."""
        net = self.actor_targ if target else self.actor
        if self.base_actor is None:
            return net(x)
        with torch.no_grad():
            base = self.base_actor(x)
        return (base + self.residual_beta * net(x)).clamp(-1.0, 1.0)

    def enable_residual(self, beta=0.1, res_l2=1.0, lr=1e-3):
        """Freeze the current (behaviour-cloned) actor as the base controller and start a fresh residual actor
        whose output layer is zero-initialised, so the combined policy starts exactly at the base policy."""
        self.base_actor = copy.deepcopy(self.actor)
        for prm in self.base_actor.parameters():
            prm.requires_grad_(False)
        dims = self.dims
        self.actor = Actor(dims['obs'], dims['goal'], dims['act']).to(self.device)
        last = [m for m in self.actor.net if isinstance(m, torch.nn.Linear)][-1]
        torch.nn.init.zeros_(last.weight)
        torch.nn.init.zeros_(last.bias)
        self.actor_targ = copy.deepcopy(self.actor)
        for prm in self.actor_targ.parameters():
            prm.requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.residual_beta, self.res_l2 = beta, res_l2

    @torch.no_grad()
    def act(self, obs, goal, noise_std=0.0, random_eps=0.0, rng=None):
        """Behaviour policy: mu(s,g) + Gaussian noise, replaced by a uniform action with prob. random_eps."""
        a = self._policy(self._input(obs[None], goal[None]))[0].cpu().numpy()
        if rng is not None and noise_std > 0:
            a = np.clip(a + noise_std * rng.standard_normal(a.shape), -1.0, 1.0)
        if rng is not None and random_eps > 0 and rng.random() < random_eps:
            a = rng.uniform(-1.0, 1.0, a.shape)
        return a.astype(np.float32)

    @torch.no_grad()
    def q_value(self, obs, goal, act=None):
        """Q1(s, g, a) for a batch; a defaults to the actor's own action (giving V(s, g))."""
        x = self._input(np.asarray(obs, np.float32), np.asarray(goal, np.float32))
        a = self._policy(x) if act is None else torch.as_tensor(act, dtype=torch.float32, device=self.device)
        return self.critic.q1_only(x, a).squeeze(-1).cpu().numpy()

    # ---------------------------------------------------------------- learning
    def update_normalizers(self, obs, goals):
        self.o_norm.update(obs)
        self.g_norm.update(goals)

    def _tensors(self, b):
        t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=self.device)  # noqa: E731
        return (self._input(t(b['obs']), t(b['g'])), self._input(t(b['obs_next']), t(b['g'])),
                t(b['actions']), t(b['rewards']).unsqueeze(-1))

    def update(self, batch, demo_batch=None):
        """One gradient step on the critic and (every policy_delay steps) on the actor.

        batch / demo_batch are dicts from HERBuffer.sample(); demo transitions also train the critic.
        Returns a dict of diagnostics.
        """
        x, x_next, a, r = self._tensors(batch)
        n_demo = 0
        if demo_batch is not None:
            xd, xd_next, ad, rd = self._tensors(demo_batch)
            n_demo = xd.shape[0]
            x, x_next = torch.cat([x, xd]), torch.cat([x_next, xd_next])
            a, r = torch.cat([a, ad]), torch.cat([r, rd])

        # ---- critic
        with torch.no_grad():
            a_next = self._policy(x_next, target=True)
            if self.algo == 'td3':
                noise = (torch.randn_like(a_next) * self.target_noise).clamp(-self.noise_clip, self.noise_clip)
                a_next = (a_next + noise).clamp(-1.0, 1.0)
                q1_t, q2_t = self.critic_targ(x_next, a_next)
                q_next = torch.min(q1_t, q2_t)
            else:
                q_next = self.critic_targ.q1_only(x_next, a_next)
            y = (r + self.gamma * q_next).clamp(-self.clip_return, 0.0)
        q1, q2 = self.critic(x, a)
        critic_loss = F.mse_loss(q1, y) + (F.mse_loss(q2, y) if self.algo == 'td3' else 0.0)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()
        self.n_updates += 1
        info = dict(critic_loss=float(critic_loss), q_mean=float(q1.mean()))

        # ---- actor (delayed for TD3)
        if self.n_updates % self.policy_delay == 0:
            if self.base_actor is not None:
                # Residual mode: improve the base controller with a bounded correction. Q term scaled by 1/mean|Q|
                # (scale-free, as in TD3+BC); an L2 penalty keeps the residual small unless the critic insists.
                res = self.actor(x)
                with torch.no_grad():
                    base = self.base_actor(x)
                pi = (base + self.residual_beta * res).clamp(-1.0, 1.0)
                q_pi = self.critic.q1_only(x, pi)
                lam = self.alpha_bc / q_pi.abs().mean().detach().clamp(min=1e-3)
                actor_loss = -lam * q_pi.mean() + self.res_l2 * (res ** 2).mean()
                info.update(residual_norm=float(res.abs().mean()), q_weight=float(lam))
                self.actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                self.actor_opt.step()
                info['actor_loss'] = float(actor_loss)
                self._soft_update()
                return info
            pi = self.actor(x)
            q_pi = self.critic.q1_only(x, pi)
            actor_loss = -q_pi.mean() + self.action_l2 * (pi ** 2).mean()
            if n_demo > 0 and self.bc_mode == 'td3bc':
                # TD3+BC balance (Fujimoto and Gu, 2021): BC always on for demo samples, Q term rescaled by
                # alpha / mean|Q| so the trade-off is independent of the critic's scale and cannot be won by
                # exploiting over-estimated Q-values (the failure we measured for the Q-filter).
                lam = self.alpha_bc / q_pi.abs().mean().detach().clamp(min=1e-3)
                bc = ((pi[-n_demo:] - a[-n_demo:]) ** 2).sum(-1).mean()
                # no action-L2 term: with Q rescaled to ~alpha it would visibly shrink the cloned actions
                actor_loss = -lam * q_pi.mean() + bc
                info.update(bc_loss=float(bc), qfilter_frac=1.0, q_weight=float(lam))
            elif n_demo > 0 and self.qfilter_bc:
                pi_d, a_d, x_d = pi[-n_demo:], a[-n_demo:], x[-n_demo:]
                with torch.no_grad():
                    q_demo = self.critic.q1_only(x_d, a_d)
                    mask = (q_demo > q_pi[-n_demo:].detach()).float()
                bc = (mask * ((pi_d - a_d) ** 2).sum(-1, keepdim=True)).sum() / n_demo
                actor_loss = actor_loss + self.lambda_bc * bc
                info.update(bc_loss=float(bc), qfilter_frac=float(mask.mean()))
            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_opt.step()
            info['actor_loss'] = float(actor_loss)
            self._soft_update()
        return info

    def pretrain_update(self, demo_batch):
        """Offline warm-up step on demonstrations only (before any interaction).

        Critic: the usual TD update on (HER-relabelled) demo transitions.
        Actor: plain (unfiltered) behaviour cloning plus the action L2 term.
        This gives the Q-filter a meaningful critic and the actor an expert-like start, fixing the
        cold-start failure we measured: with a randomly initialised, nearly flat critic the Q-filter
        rejected ~93% of demonstration actions (cf. DAPG's BC pre-training, Rajeswaran et al., 2018).
        """
        x, x_next, a, r = self._tensors(demo_batch)
        with torch.no_grad():
            a_next = self.actor_targ(x_next)
            if self.algo == 'td3':
                noise = (torch.randn_like(a_next) * self.target_noise).clamp(-self.noise_clip, self.noise_clip)
                q1_t, q2_t = self.critic_targ(x_next, (a_next + noise).clamp(-1.0, 1.0))
                q_next = torch.min(q1_t, q2_t)
            else:
                q_next = self.critic_targ.q1_only(x_next, a_next)
            y = (r + self.gamma * q_next).clamp(-self.clip_return, 0.0)
        q1, q2 = self.critic(x, a)
        critic_loss = F.mse_loss(q1, y) + (F.mse_loss(q2, y) if self.algo == 'td3' else 0.0)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()
        pi = self.actor(x)
        bc = ((pi - a) ** 2).sum(-1).mean()  # no action-L2 term here: pure imitation of the expert
        self.actor_opt.zero_grad(set_to_none=True)
        bc.backward()
        self.actor_opt.step()
        self._soft_update()
        return dict(critic_loss=float(critic_loss), bc_loss=float(bc), q_mean=float(q1.mean()))

    @torch.no_grad()
    def _soft_update(self):
        """Polyak averaging: theta' <- tau * theta + (1 - tau) * theta'."""
        for net, targ in ((self.actor, self.actor_targ), (self.critic, self.critic_targ)):
            for p, pt in zip(net.parameters(), targ.parameters()):
                pt.mul_(1.0 - self.tau).add_(self.tau * p)

    # ----------------------------------------------------------- persistence
    def state_dict(self):
        d = dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                 o_norm=self.o_norm.state_dict(), g_norm=self.g_norm.state_dict(),
                 dims=self.dims, algo=self.algo, residual_beta=self.residual_beta)
        if self.base_actor is not None:
            d['base_actor'] = self.base_actor.state_dict()
        return d

    def load_state_dict(self, d):
        if 'base_actor' in d:
            self.enable_residual(d.get('residual_beta', 0.1))
            self.base_actor.load_state_dict(d['base_actor'])
        self.actor.load_state_dict(d['actor'])
        self.critic.load_state_dict(d['critic'])
        self.o_norm.load_state_dict(d['o_norm'])
        self.g_norm.load_state_dict(d['g_norm'])
