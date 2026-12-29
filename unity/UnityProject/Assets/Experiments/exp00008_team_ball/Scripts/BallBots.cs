using UnityEngine;

/// <summary>
/// 手で書いた相手(評価用。学習では使わない)。場の中の位置を直接見て、方策と同じ 4 つの枝の行動を決める。
///
///   Chaser: ボールの「相手のゴールと反対側」に回り込み、相手のゴールの向きを向いたら前に進んで蹴る
///   Keeper: 自分のゴールとボールを結ぶ線の上(ゴールから 1.5 m)で待ち、ボールが近づいたら蹴り返す
///   Support: ボールと相手のゴールの間(ボールから 40%)の、ボールと反対の横で待つ。ボールが 2 m 以内なら Chaser と同じ
/// </summary>
public static class BallBots
{
    const float TurnDeadZone = 8f, WalkAngle = 50f;

    public static void Act(BallAgent agent, BallAgent.Controller kind, int[] action)
    {
        System.Array.Clear(action, 0, 4);
        var arena = agent.Arena;
        var ball = arena.transform.InverseTransformPoint(arena.BallBody.position);
        var self = arena.transform.InverseTransformPoint(agent.transform.position);
        ball.y = self.y = 0f;
        switch (kind)
        {
            case BallAgent.Controller.Chaser:
                Chase(agent, self, ball, action);
                break;
            case BallAgent.Controller.Keeper:
                var own = BallArena.GoalCenter(1 - agent.Team);  // 自分のゴール = 相手が攻めるゴール
                var guard = own + (ball - own).normalized * 1.5f;
                guard.z = Mathf.Clamp(guard.z, -BallArena.GoalHalfWidth, BallArena.GoalHalfWidth);
                if ((ball - self).magnitude < 1.5f) Chase(agent, self, ball, action);
                else if ((guard - self).magnitude > 0.4f) WalkTo(agent, guard, action);
                else Face(agent, ball, action);
                break;
            case BallAgent.Controller.Support:
                var goal = BallArena.GoalCenter(agent.Team);
                var spot = ball + (goal - ball) * 0.4f;
                spot.z += ball.z > 0f ? -2f : 2f;
                spot.z = Mathf.Clamp(spot.z, -BallArena.HalfWidth + 0.8f, BallArena.HalfWidth - 0.8f);
                if ((ball - self).magnitude < 2f) Chase(agent, self, ball, action);
                else if ((spot - self).magnitude > 0.5f) WalkTo(agent, spot, action);
                else Face(agent, ball, action);
                break;
        }
    }

    /// <summary>ボールの後ろ(相手のゴールと反対側)に回り込み、向きがそろったら前に進んで蹴る。</summary>
    static void Chase(BallAgent agent, Vector3 self, Vector3 ball, int[] action)
    {
        var toGoal = BallArena.GoalCenter(agent.Team) - ball;
        toGoal.y = 0f;
        toGoal.Normalize();
        var behind = ball - toGoal * 0.8f;
        var ahead = Vector3.Dot(self - ball, toGoal);  // 正ならボールより相手のゴールの側にいる
        if (ahead > -0.3f && (self - ball).magnitude < 2.5f)
        {
            // ボールを自分のゴールへ押さないよう、横に回り込む
            var side = Vector3.Cross(Vector3.up, toGoal) * (Vector3.Dot(self - ball, Vector3.Cross(Vector3.up, toGoal)) >= 0f ? 1f : -1f);
            WalkTo(agent, ball - toGoal * 0.8f + side * 1.2f, action);
            return;
        }
        if ((behind - self).magnitude > 0.5f && !agent.BallInKickZone())
        {
            WalkTo(agent, behind, action);
            return;
        }
        // ボールのすぐ後ろ: 相手のゴールへ向いて進み、蹴る
        Face(agent, ball + toGoal * 3f, action);
        action[0] = 1;
        var facing = agent.Arena.transform.InverseTransformDirection(agent.transform.forward);
        // 蹴る向きは、選べる角度(5° 刻み)のうち相手のゴールの向きに最も近いもの
        var toGoalAngle = Vector3.SignedAngle(new Vector3(facing.x, 0f, facing.z), toGoal, Vector3.up);
        if (Mathf.Abs(toGoalAngle) < 25f && agent.BallInKickZone())
            action[3] = BallAgent.KickStraight + Mathf.RoundToInt(Mathf.Clamp(toGoalAngle, -30f, 30f) / 5f);
    }

    /// <summary>target(場の座標)へ向いて歩く。</summary>
    static void WalkTo(BallAgent agent, Vector3 target, int[] action)
    {
        var angle = Face(agent, target, action);
        if (Mathf.Abs(angle) < WalkAngle) action[0] = 1;
    }

    /// <summary>target(場の座標)の方へ曲がる。target までの角度(度、右が正)を返す。</summary>
    static float Face(BallAgent agent, Vector3 target, int[] action)
    {
        var local = agent.transform.InverseTransformPoint(agent.Arena.transform.TransformPoint(target));
        var angle = Mathf.Atan2(local.x, local.z) * Mathf.Rad2Deg;
        action[2] = angle > TurnDeadZone ? 2 : angle < -TurnDeadZone ? 1 : 0;
        return angle;
    }
}
