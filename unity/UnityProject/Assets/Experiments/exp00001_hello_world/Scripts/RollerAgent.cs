using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;

/// <summary>
/// 床の上の球(エージェント)が、ランダムな位置に置かれる箱(目標)まで転がって行く課題のエージェント。
///
/// - 観測(8 次元): 目標の位置(x, y, z)、自分の位置(x, y, z)、自分の速度(x, z)
/// - 行動(連続値 2 次元): 水平の x 方向・z 方向に加える力(-1〜1 を ForceMultiplier 倍する)
/// - 報酬: 目標に十分近づいたら +1 でエピソード終了。床から落ちたら報酬なしで終了
/// </summary>
public class RollerAgent : Agent
{
    /// <summary>目標の箱。</summary>
    public Transform Target;

    /// <summary>行動(-1〜1)に掛けて、球に加える力にする係数。</summary>
    public float ForceMultiplier = 10f;

    /// <summary>目標に届いたとみなす距離(球の半径 0.5 + 箱の半分の対角 約 0.7 + 余裕)。</summary>
    const float ReachDistance = 1.42f;

    /// <summary>目標を置く範囲(床の中心から各軸 ±この値)。床は 20 x 20。</summary>
    const float TargetRange = 8f;

    Rigidbody body;

    public override void Initialize()
    {
        body = GetComponent<Rigidbody>();
    }

    public override void OnEpisodeBegin()
    {
        // 床から落ちていたら、中央に戻して止める。落ちていなければ、今の位置から続ける
        if (transform.localPosition.y < 0)
        {
            body.angularVelocity = Vector3.zero;
            body.linearVelocity = Vector3.zero;
            transform.localPosition = new Vector3(0, 0.5f, 0);
        }

        // 目標を床の上のランダムな位置に置く
        Target.localPosition = new Vector3(
            Random.Range(-TargetRange, TargetRange), 0.5f, Random.Range(-TargetRange, TargetRange));
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        sensor.AddObservation(Target.localPosition);   // 3
        sensor.AddObservation(transform.localPosition); // 3
        sensor.AddObservation(body.linearVelocity.x);   // 1
        sensor.AddObservation(body.linearVelocity.z);   // 1
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        var force = new Vector3(actions.ContinuousActions[0], 0, actions.ContinuousActions[1]);
        body.AddForce(force * ForceMultiplier);

        if (Vector3.Distance(transform.localPosition, Target.localPosition) < ReachDistance)
        {
            SetReward(1.0f);
            EndEpisode();
        }
        else if (transform.localPosition.y < 0)
        {
            EndEpisode();
        }
    }

    /// <summary>手で動かすとき(学習なしで動作を確かめるとき)の行動。矢印キー / WASD。</summary>
    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var continuous = actionsOut.ContinuousActions;
        continuous[0] = Input.GetAxis("Horizontal");
        continuous[1] = Input.GetAxis("Vertical");
    }
}
