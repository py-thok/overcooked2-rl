using System.Text;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace OC2StateBridge
{
    public static partial class StateExtractor
    {
        /// <summary>Export complete level rules, recipes, physics & scoring config (GET_LEVELINFO_FRESH command).</summary>
        public static string CollectLevelInfo(ServerKitchenFlowControllerBase flow)
        {
            StringBuilder sb = new StringBuilder(8192);
            JsonWriter w = new JsonWriter(sb);
            w.BeginObject();
            w.Key("scene"); w.Value(SceneManager.GetActiveScene().name);
            KitchenLevelConfigBase cfg = null;
            try { cfg = GameUtils.GetLevelConfig() as KitchenLevelConfigBase; } catch { }
            if (cfg != null)
            {
                w.Key("time_limit"); w.Value(cfg.GetTimeLimit());
                w.Key("order_lifetime"); w.Value(cfg.m_orderLifetime);
                w.Key("time_between_orders"); w.Value(cfg.m_timeBetweenOrders);
                w.Key("plate_return_time"); w.Value(cfg.m_plateReturnTime);
                w.Key("recipes_before_timer_starts"); w.Value(cfg.m_recipesBeforeTimerStarts);
                if (cfg.m_hazardInfo != null && cfg.m_hazardInfo.FireConfigData != null)
                {
                    FireConfigData fc = cfg.m_hazardInfo.FireConfigData;
                    w.Key("fire_config");
                    w.BeginObject();
                    w.Key("flammability_time"); w.Value(fc.FlammabilityTime);
                    w.Key("fire_recovery_time"); w.Value(fc.FireRecoveryTime);
                    w.Key("cooldown_time"); w.Value(fc.CooldownTime);
                    w.Key("encouragement_supressed_time"); w.Value(fc.EncouragementSupressedTime);
                    w.Key("cooldown_supressed_time"); w.Value(fc.CooldownSupressedTime);
                    w.EndObject();
                }
                RoundData rd = null;
                try { rd = cfg.GetRoundData(); } catch { }
                w.Key("recipes");
                w.BeginArray();
                if (rd != null && rd.m_recipes != null && rd.m_recipes.m_recipes != null)
                {
                    foreach (RecipeList.Entry entry in rd.m_recipes.m_recipes)
                    {
                        if (entry == null || entry.m_order == null) continue;
                        w.BeginObject();
                        w.Key("name"); w.Value(entry.m_order.name);
                        w.Key("score"); w.Value(entry.m_scoreForMeal);
                        w.Key("weight"); w.Value(entry.m_weight);
                        w.Key("tree"); WriteOrderDefNode(w, entry.m_order);
                        w.EndObject();
                    }
                }
                w.EndArray();
            }
            GameConfig gc = null;
            try { gc = GameUtils.GetGameConfig(); } catch { }
            if (gc != null)
            {
                w.Key("timeout_penalty"); w.Value(gc.RecipeTimeOutPointLoss);
                w.Key("singleplayer_chop_multiplier"); w.Value(gc.SingleplayerChopTimeMultiplier);
                w.Key("tip_boundaries");
                w.BeginArray();
                if (gc.TipBoundaries != null)
                {
                    foreach (RecipeTipBoundary tb in gc.TipBoundaries)
                    {
                        w.BeginObject();
                        w.Key("pct"); w.Value(tb.PercentageTimeRemaining);
                        w.Key("score"); w.Value(tb.ScoreValue);
                        w.EndObject();
                    }
                }
                w.EndArray();
            }
            KitchenFlowControllerBase kfc = UnityEngine.Object.FindObjectOfType<KitchenFlowControllerBase>();
            if (kfc != null)
            {
                w.Key("max_orders"); w.Value(kfc.m_maxOrdersAllowed);
            }
            try
            {
                FireExtinguishSpray fes = UnityEngine.Object.FindObjectOfType<FireExtinguishSpray>();
                if (fes != null)
                {
                    w.Key("extinguisher_config");
                    w.BeginObject();
                    w.Key("extinguish_time"); w.Value(fes.m_exinguishTime);
                    w.Key("spray_angle"); w.Value(fes.m_sprayAngleInDegrees);
                    w.Key("spray_distance"); w.Value(fes.m_sprayDistance);
                    w.EndObject();
                }
                WashingStation wsCfg = UnityEngine.Object.FindObjectOfType<WashingStation>();
                if (wsCfg != null)
                {
                    w.Key("wash_time"); w.Value(wsCfg.m_cleanPlateTime);
                }
            }
            catch { }
            // Player physics params from first PlayerControls
            if (_players != null && _players.Length > 0 && _players[0] != null)
            {
                PlayerControls pc = _players[0].GetComponent<PlayerControls>();
                if (pc != null && pc.Movement != null)
                {
                    w.Key("movement");
                    w.BeginObject();
                    w.Key("run_speed"); w.Value(pc.Movement.RunSpeed);
                    w.Key("turn_speed"); w.Value(pc.Movement.TurnSpeed);
                    w.Key("dash_speed"); w.Value(pc.Movement.DashSpeed);
                    w.Key("dash_time"); w.Value(pc.Movement.DashTime);
                    w.Key("dash_cooldown"); w.Value(pc.Movement.DashCooldown);
                    w.Key("max_speed"); w.Value(pc.Movement.MaxSpeed);
                    w.Key("pickup_delay"); w.Value(pc.m_pickupDelay);
                    w.EndObject();
                }
                AttachmentThrower thr = _players[0].GetComponent<AttachmentThrower>();
                if (thr != null)
                {
                    w.Key("throw");
                    w.BeginObject();
                    w.Key("force"); w.Value(thr.m_throwForce);
                    w.Key("inclination"); w.Value(thr.m_throwInclination);
                    w.EndObject();
                }
                try
                {
                    AnimationEventData aed = _players[0].GetComponentInChildren<AnimationEventData>();
                    if (aed != null)
                    {
                        float clipDur = 0f, trigTime = 0f;
                        aed.GetTriggerData("Chop", "Impact", out clipDur, out trigTime);
                        w.Key("chop_clip_duration"); w.Value(clipDur);
                        w.Key("chop_trigger_time"); w.Value(trigTime);
                    }
                }
                catch { }
            }
            // Export available campaign scenes from SceneDirectoryData for multi-level export
            try
            {
                GameSession sess = GameUtils.GetGameSession();
                SceneDirectoryData dir = sess != null && sess.Progress != null ? sess.Progress.GetSceneDirectory() : null;
                if (dir != null && dir.Scenes != null)
                {
                    w.Key("campaign_scenes");
                    w.BeginArray();
                    for (int i = 0; i < dir.Scenes.Length; i++)
                    {
                        if (dir.Scenes[i] == null || dir.Scenes[i].SceneVarients == null) continue;
                        for (int v = 0; v < dir.Scenes[i].SceneVarients.Length; v++)
                        {
                            if (dir.Scenes[i].SceneVarients[v] != null && !string.IsNullOrEmpty(dir.Scenes[i].SceneVarients[v].SceneName))
                            {
                                w.Value(dir.Scenes[i].SceneVarients[v].SceneName);
                                break;
                            }
                        }
                    }
                    w.EndArray();
                }
            }
            catch { }
            w.EndObject();
            return sb.ToString();
        }

        private static void WriteOrderDefNode(JsonWriter w, OrderDefinitionNode node)
        {
            if (node == null) { w.Null(); return; }
            w.BeginObject();
            w.Key("type"); w.Value(node.GetType().Name);
            w.Key("name"); w.Value(node.name);
            CookedCompositeOrderNode ccon = node as CookedCompositeOrderNode;
            if (ccon != null)
            {
                w.Key("cooking_step"); w.Value(ccon.m_cookingStep != null ? ccon.m_cookingStep.name : null);
                w.Key("progress"); w.Value(ccon.m_progress.ToString());
            }
            MixedCompositeOrderNode mcon = node as MixedCompositeOrderNode;
            if (mcon != null)
            {
                w.Key("cooking_step"); w.Value("Mixer");
                w.Key("progress"); w.Value(mcon.m_progress.ToString());
            }
            CompositeOrderNode comp = node as CompositeOrderNode;
            if (comp != null && comp.m_composition != null)
            {
                w.Key("children");
                w.BeginArray();
                foreach (OrderDefinitionNode child in comp.m_composition)
                    WriteOrderDefNode(w, child);
                w.EndArray();
            }
            w.EndObject();
        }
    }
}
