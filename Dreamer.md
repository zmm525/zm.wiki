# 一.World Model

一些说辞：来自文章“Vision-Based Autonomous Car Racing Using Deep
Imitative Reinforcement Learning”

自动驾驶赛车是机器人控制领域的一项具有挑战性的任务。传统的模块化方法需要精确的映射、定位和规划，这使得它们的计算效率低，对环境变化敏感。最近，基于深度学习的端到端系统在自动驾驶/赛车方面显示出了很有希望的结果。

RL训练策略，通过与环境的互动来最大化未来奖励的总和，其中网络的预测会影响未来的状态。因此，它很自然地适合于顺序任务。然而，目前的无模型RL算法的训练成本相当昂贵，通常需要数百万次的试错时间步长，并且由于在训练过程中应用次优策略，有永久损害物理代理的风险。因此，它们通常被限制在模拟环境中，用于安全关键任务，如自动赛车。

基于模型的RL方法所面临的困难是：
* 一方面，为了更有效地学习环境，需要更强大、表达力更高的模型。
* 另一方面，强化学习难以学习大型模型数以百万计的权重（奖励分配的搜索空间太大）。

因此，让一个较大的复杂模型专门负责学习环境，不涉及奖励分配问题。同时让一个较小的模型执行任务，这样较大的复杂模型就不会影响奖励分配的搜索空间，而较小模型可以通过“询问”较大模型，获取对环境的理解，从而更好地学习。由一个大的模型（world model）负责建模环境，小的控制模型去执行动作与环境交互。
整个模型由三个组件构成：视觉组件、记忆组件、控制组件。
1. 视觉组件（V）

目的是学习每个观察到的输入帧的抽象、压缩表示。使用变分自动编码器（VAE），将输入图像帧转化为潜在向量z

<div align=center><img src="https://github.com/zmm525/zm/blob/master/images/V.png" width=" 600 "></div>

2. 记忆组件（M）

基于循环神经网络实现，目的是预测未来，即下一个向量z，输出层采用MDN(混合密度网络)，输出潜向量的高斯混合分布。RNN建模P(zt+1|at，zt，ht)。

<div align=center><img src="https://github.com/zmm525/zm/blob/master/images/M.png" width=" 500 "></div>

3. 控制组件（C）

控制组件负责确定要采取的行动过程，与环境进行交互。实验中，使C模型尽可能地简单，并与V和M分开进行训练，这样Agent的大部分复杂性就存在于世界模型(V和M)中。
C是一个简单的单层线性模型，它将zt和ht直接映射到每个时间步长的动作。

4. V+M+C

以下流程图说明了V、M和C如何与环境交互。在每个时间步t进行处理，V模型产生潜在向量zt。C的输入是潜在向量zt和隐藏状态ht。通过计算输出t时刻产生的动作，用于运动控制，并与环境产生交互。然后记忆组件M将当前zt和at作为输入，更新自己的隐藏状态，以产生在t+1时刻使用的ht+1。

<div align=center><img src="https://github.com/zmm525/zm/blob/master/images/V%2BM%2BC.png" width=" 500 "></div>


从组件交互图中可以看到，控制模型（C）并不直接接触环境（observation），它对环境的感知，完全依赖于world model。那么，如果world model提供给控制器的并不是基于真实环境观测所得，而是自行编造出来的幻觉会怎么样？事实上，由于控制器模型对环境的感知完全依赖世界模型，它并不能区分真实和虚幻。因此，它可以在世界模型为它编造的“梦境”中学习。如果世界模型虚构的“梦境”足够好，那么控制者模型在梦境中所学能够在以后迁移到真实场景中。


# 二.Dreamer Agent

Dreamer Agent由动力学模型学习、行为学习、环境交互所构成。

* 动力学模型学习：从过去的经验数据集中学习潜在动力学模型（即前文提到的World Model，这是一个对环境建模的过程）:

<div align=center><img src="https://github.com/zmm525/zm/blob/master/images/%E5%8A%A8%E5%8A%9B%E5%AD%A6%E6%A8%A1%E5%9E%8B.png" width="  "></div>

* 行为学习：在动力学模型产生的想象中通过Actor-Critic进行行为学习。

<div align=center><img src="https://github.com/zmm525/zm/blob/master/images/Actor-Critic.png" width="  "></div>

* 环境交互：在环境中执行学习到的行动模型，收集新经验增长数据集。

整个算法的流程如下：

<div align=center><img src="https://github.com/zmm525/zm/blob/master/images/dream.png" width="  "></div>

# 三.Dreamer Car

1. RL设置

<div align=center><img src="https://github.com/zmm525/zm/blob/master/images/Dreamer%20Car.png" width="  "></div>

采用以上所描述的Dreamer方法，不同之处在于提出了两个观测模型，对比泛化能力。
* Distance reconstruction（距离重建）
用每个激光雷达在每个时间步测量的距离来表示。在这种情况下，观测值既是表示模型的输入，也是观测模型的输出。观测模型是一个MLP，它计算每条射线的高斯分布的平均值和标准偏差。
* Occupancy reconstruction（占用重建）
在每个时间步长上建立周围的占用率地图。具体来说，重建区域以Agent位置为中心，半径为5米。观测模型是一个计算伯努利分布的平均值的卷积网络,每个值都是周围地图中像素占用率的一个指标。
2. 地图信息
* Dreamer Car所使用的地图信息

<div align=center><img src="https://github.com/zmm525/zm/blob/master/images/Track.png" width="  "></div>

* MPC所使用的地图信息

<div align=center><img src="https://github.com/zmm525/zm/blob/master/images/MPC%E8%BD%A8%E9%81%9318.43m.png" width="  "></div>

长度为18.43m,小车速度最高达到3m/s。

3 .速度问题

<div align=center><img src="https://github.com/zmm525/zm/blob/master/images/%E9%80%9F%E5%BA%A6.png" width="  "></div>

从结果图来看，在保证不发生碰撞的同时，速度基本能够达到3m/s以上。


# 参考文献

* [1]Ha D, Schmidhuber J. World models[J]. arXiv preprint arXiv:1803.10122, 2018.
* [2] Hafner D ,  Lillicrap T ,  Ba J , et al. Dream to Control: Learning Behaviors by Latent Imagination[J].  2019.
* [3] Brunnbauer A ,  Berducci L ,  Brandsttter A , et al. Model-based versus Model-free Deep Reinforcement Learning for Autonomous Racing Cars[J].  2021.