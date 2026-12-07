<!-- HEADER -->

<p align="center">
  <img src="./assets/pricing_header.png" width="100%" alt="Dynamic Pricing for Hotel Revenue Management Header" />
</p>

<h1 align="center">Dynamic Pricing for Hotel Revenue Management with Reinforcement Learning</h1>

<p align="center">
  <i>Dynamic Pricing · Master Thesis · Politecnico di Milano</i>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-2F5D50?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Stable--Baselines3-PPO-2F5D50?style=for-the-badge" alt="Stable-Baselines3" />
  <img src="https://img.shields.io/badge/Gymnasium-Env-2F5D50?style=for-the-badge" alt="Gymnasium" />
  <img src="https://img.shields.io/badge/MLflow-Tracking-2F5D50?style=for-the-badge&logo=mlflow&logoColor=white" alt="MLflow" />
</p>

<!-- KEY METRICS -->

<table align="center">
  <tr>
    <td align="center"><h2>3</h2>Room Categories</td>
    <td align="center"><h2>365</h2>Days per Episode</td>
    <td align="center"><h2>PPO</h2>RL Agent</td>
	<td align="center"><h2>+XX%</h2>Revenue vs. Best Baseline</td>
  </tr>
</table>

---

> [!NOTE]
> Work in progress: this README is not finished yet.

## 📝 Abstract

This project studies **dynamic hotel pricing** as a sequential decision problem and solves it
with **Reinforcement Learning**. A custom Gymnasium environment simulates one year of hotel
operations, including stochastic booking requests, price-sensitive customers, room
alternatives and cancellations.

Prices are not chosen directly. Every day, the agent controls how fast the **BAR (Best
Available Rate)** level of each future night increases. It does this through a **Bernstein
polynomial** that maps the current occupancy of a night to the probability of raising its
price level. The policy is trained with **Proximal Policy Optimization (PPO)** to maximise
net booking revenue.

The learned policy is compared with three fixed baselines:

- **Random** — random Bernstein coefficients.
- **Constant BAR** — prices never increase.
- **Always increment** — the BAR level rises at every step.

Results are averaged over multiple training seeds and fixed evaluation scenarios.

## 🏨 Simulated Environment

No real booking data is used: every component of the market is **simulated**. The only
external input is the BAR price table ([data/bar_table.csv](data/bar_table.csv)).

### Hotel

- Three room categories with 1, 2 and 3 guests per room. In the `long` preset they have
  100, 50 and 30 rooms.
- Episode: 1 January – 31 December 2025, with one step per day.
- Booking horizon: from tomorrow up to 360 days ahead, shown to the agent as 12 windows of 30 days.
- Seasonality: January, February, July, August, September and December are **high season**.

### Booking Requests

Requests are generated in advance for the whole calendar and seeded for reproducibility
([request_generator.py](pricing_advertising/requests/request_generator.py)).

| Component | Model |
| --- | --- |
| Daily number of requests | $\mathcal{N}(\mu_s, (0.1\,\mu_s)^2)$, with $\mu_s = 1.2\,\bar\mu$ in high season, lower-bounded at $0.2\,\bar\mu$ |
| Booking advance | Linearly decreasing weights over 1…360 days, doubled for high-season arrival dates |
| Length of stay | $\lceil X \rceil$, $X \sim \text{LogNormal}(0.9,\,0.6)$, truncated at 7 nights |
| Number of guests / category | Sampled in proportion to the number of rooms per category |

### Customer Acceptance

Customers accept or reject an offer according to a **logistic model**
([logistic_function.py](pricing_advertising/acceptance/logistic_function.py)). Each offered
stay has a reference daily price, computed night by night from the category base price,
the season and the booking advance:

$$
p_{\text{ref}} = \frac{p_0^{(c)}}{L}\sum_{n=1}^{L} m_{\text{season}}(n)\, f_{\text{adv}}(n)
$$

Where:

- $L$ is the length of stay and $n$ indexes its nights.
- $m_{\text{season}} = 1.1$ in high season.
- $f_{\text{adv}}$ decays linearly from $1.0$ for a same-day booking to $0.8$ at 360 days of advance.

The acceptance probability is:

$$
P(\text{accept}) = \frac{1}{1 + \exp\left(\beta\,\dfrac{p_{\text{offer}} - p_{\text{ref}}}{\sigma_c}\right)}
$$

Where:

- $p_{\text{offer}}$ is the average offered daily price.
- $\beta = 1$.
- $\sigma_c \in \{30, 45, 60\}$, one value per room category.

### Alternatives

If the requested category or period is unavailable, the hotel may offer **one alternative**:
a different room category or a different period. A customer is 20% less likely to accept an
offer whose period has changed. Each alternative can be switched on or off in the config
(`allow_category_alternative`, `allow_period_alternative`).

### Cancellations

At confirmation, each booking gets a cancellation probability from a logistic regression
([cancellation.py](pricing_advertising/requests/cancellation.py)):

$$
\mathrm{logit}(p_{\text{cancel}}) = \mathrm{logit}(p_0) + \beta_p x_p + \beta_s x_s + \beta_a x_a
$$

The three covariates are:

- $x_p$ — relative deviation of the booked price from the reference price.
- $x_s$ — fraction of booked nights that fall in high season.
- $x_a$ — log of the booking advance.

If the booking is drawn to cancel, the cancellation date is sampled between booking and
check-in, with slightly higher weight near both ends. The released rooms can be sold again
immediately, and the full booking value is refunded on the cancellation day.

### Warmup

So that the hotel is not empty on 1 January, each reset first simulates `warmup_days` before
the episode start. These days use a frozen copy of the current policy. Warmup days produce no
reward and no training steps.

## 🧠 Methodology

### 1. MDP Formulation

**Observation** — a dictionary with:

| Key | Shape | Description |
| --- | --- | --- |
| `occupancy` | 3 × 12 | Booked room-nights / capacity, per category and 30-day window |
| `demand` | 3 × 12 | Normalised requests received, per category and window |
| `bar_levels` | 3 × 12 | Mean BAR level / max level, per category and window |
| `today` | 1 | Progress through the episode |
| `seasonality` | {0,1} | Current season |
| `calendar` | 2 | $(\sin, \cos)$ of the day of the year |

**Action** — a tensor of shape 3 × 2 × 4, values in $[0,1]$: one set of 4 Bernstein
coefficients for each room category and each season.

**Reward** — the net revenue of the day:

$$
r_t = \text{gross booking revenue}_t - \text{refunds}_t
$$

The full value of a booking is earned on its confirmation day.

### 2. BAR Pricing via Bernstein Polynomials

Each future night $d$ and category $c$ has a BAR level $\ell_{c,d}$, initialised to 1. The
price is read from the BAR table: $p_{c,d} = \text{BAR}[c][\ell_{c,d}]$.

Every step, before today's requests are priced, each future night's level increases by 1
with probability:

$$
P(\ell_{c,d} \leftarrow \ell_{c,d}+1) = \frac{1}{4}\sum_{k=0}^{3} \beta_k \binom{3}{k}\, o^k (1-o)^{3-k},
\qquad \beta_k = \sum_{j \le k} \theta_j
$$

Where:

- $o$ is the current occupancy of that night.
- $\theta$ are the action coefficients selected by the night's season.

The cumulative sum makes the curve non-decreasing in occupancy: the fuller a night is, the
more likely its price is to rise. Levels only go up and are capped at the table maximum.
([bernstein_model.py](pricing_advertising/pricing_model/bernstein_model.py))

### 3. Daily Simulation Step

```mermaid
flowchart LR
    A[Process due cancellations] --> B[Fetch today's requests]
    B --> C[Availability check]
    C --> D[Update BAR levels<br/>Bernstein policy]
    D --> E[Quote prices from BAR table]
    E --> F[Logistic acceptance]
    F --> G[Confirm / offer alternative]
    G --> H[Register bookings<br/>sample cancellation]
    H --> I[Reward = revenue − refunds]
```

### 4. Baselines

| Policy | Behaviour |
| --- | --- |
| Random | Uniformly random Bernstein coefficients at every step |
| Constant BAR | All coefficients 0: prices stay at the initial level |
| Always increment | BAR level raised by 1 at every step for every night |

## ⚙️ Training Setup

Training uses PPO from Stable-Baselines3 with a `MultiInputPolicy`. Several seeds are
trained in parallel processes, and everything is tracked with MLflow. Each experiment is
defined by a JSON file in [configs/](configs/) and validated with Pydantic.

| Hyperparameter | Value (`long.json`) |
| --- | --- |
| Total timesteps | 1,000,000 |
| Parallel environments | 4 |
| Rollout length (`n_steps`) | 730 |
| Batch size | 365 |
| Epochs per update | 10 |
| Learning rate | 3e-4 |
| Discount $\gamma$ | 0.999 |
| GAE $\lambda$ | 0.98 |
| Clip range | 0.2 |
| Entropy coefficient | 0.0 |
| Network | $\pi$: [64, 64], $V$: [64, 64] |
| Reward normalisation | `VecNormalize` (reward only, clip 10) |
| Training seeds | 8 |
| Evaluation | Every 10,000 vectorized steps on 4 fixed evaluation seeds |

```bash
make dev-sync                                         # install dependencies with uv
python -m pricing_advertising --config configs/long.json
python -m pricing_advertising --config configs/quick.json --check-config
```

## 📊 Experimental Results

Policies are compared by net annual revenue, averaged over evaluation episodes within each
seed and then over seeds.

| TBD | TBD | TBD |
| :---: | :---: | :---: |
| PPO mean revenue | Best baseline | Improvement |

![Learning curve](assets/learning_curve.png)
*Mean evaluation reward vs. training timesteps, with baseline reference lines.*

![Occupancy](assets/occupancy.png)
*Occupancy per room category over the episode.*

![BAR trajectories](assets/bar_levels.png)
*BAR level evolution for selected stay dates.*

| Policy | Net revenue (€) | Occupancy (%) | Acceptance rate (%) | Cancellations |
| --- | --- | --- | --- | --- |
| PPO | TBD | TBD | TBD | TBD |
| Random | TBD | TBD | TBD | TBD |
| Constant BAR | TBD | TBD | TBD | TBD |
| Always increment | TBD | TBD | TBD | TBD |

## 📁 Repository Structure

- 📂 [configs/](configs/) — Experiment presets (`quick`, `medium`, `long`).
- 📂 [data/](data/) — BAR price table.
- 📂 [pricing_advertising/](pricing_advertising/)
  - 📂 `environment/` — `PricingEnv` Gymnasium environment.
  - 📂 `requests/` — Request generator, offers and cancellation model.
  - 📂 `acceptance/` — Logistic and threshold acceptance models.
  - 📂 `pricing_model/` — BAR table and Bernstein model.
  - 📂 `hotel/` — Hotel and room inventory.
  - 📂 `training/` — PPO training, multi-seed runner, warmup policy, baselines, Optuna tuning.
  - 📂 `plots/` — Trackers, callbacks and MLflow evaluation plots.
  - 📂 `diagnostics/` — Acceptance curves, sensitivity analyses, fixed-policy diagnostics.
  - 📂 `cprofile/` — Profiling scripts.
  - 📄 `config.py` — Pydantic experiment schema.
- 📂 [tests/](tests/) — Pytest suite.
- 📄 [Makefile](Makefile) — `format`, `lint`, `test`, `all-validation`.
- 📝 [README.md](README.md) — Project documentation.

## 👥 Contributors

- [Giulia Forasassi](https://github.com/GiuliaForasassi)