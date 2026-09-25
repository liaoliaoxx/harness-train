import json
import shutil
import tempfile
import unittest
from pathlib import Path

from harness.training.runners.alfworld_optimizer import (
    METHOD_PHASES,
    Optimizer,
    reward_key,
    summarize_results,
)
from harness.training.runners.alfworld_pipeline import Pipeline, read_json, write_json


class AlfworldOptimizerTest(unittest.TestCase):
    def test_method_phase_contract_covers_all_table10_methods(self):
        self.assertEqual((('rl', None),), METHOD_PHASES['full-rl'])
        self.assertEqual('correct', METHOD_PHASES['correct-sft'][0][1])
        self.assertEqual('skillgrad', METHOD_PHASES['skillgrad-full-rl'][0][0])
        self.assertEqual((('autosaddler', None),), METHOD_PHASES['stht-autosaddler'])

    def test_autosaddler_state_records_shared_stht_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'shared-candidate'
            source.mkdir()
            write_json(source / 'manifest.json', {
                'harnessId': 'shared-stht-candidate',
                'contentDigest': 'shared-digest',
            })
            marker = (
                root / 'output/table10/methods/pi/stht-all-failure'
                / 'checkpoints/stht_sft/manifest.json'
            )
            write_json(marker, {
                'candidatePath': str(source),
                'candidateContentDigest': 'shared-digest',
            })
            optimizer = Optimizer.__new__(Optimizer)
            optimizer.method = 'stht-autosaddler'
            optimizer.harness = 'pi'
            optimizer.config = {'outputRoot': str(root / 'output')}
            optimizer.candidate_root = root / 'autosaddler-candidates'
            optimizer.stage_initial = lambda: source
            state = optimizer.initial_state()
            self.assertEqual('shared-stht-candidate', state['currentCandidateId'])
            self.assertEqual('shared-digest', state['sourceCandidateContentDigest'])
            self.assertEqual(str(marker), state['sourceCheckpoint'])

    def test_reward_is_success_first_then_steps(self):
        high_success = {'successRate': 0.6, 'meanEnvironmentSteps': 50, 'completedCount': 10}
        low_success = {'successRate': 0.5, 'meanEnvironmentSteps': 1, 'completedCount': 10}
        fewer_steps = {'successRate': 0.6, 'meanEnvironmentSteps': 20, 'completedCount': 10}
        self.assertGreater(reward_key(high_success), reward_key(low_success))
        self.assertGreater(reward_key(fewer_steps), reward_key(high_success))

    def test_summary_counts_only_verified_complete_success(self):
        results = [
            {'complete': True, 'score': {'success': True, 'environmentSteps': 4}, 'actor': {'usage': {'input': 3}}},
            {'complete': True, 'score': {'success': False, 'environmentSteps': 8}, 'actor': {'usage': {'input': 5}}},
            {'complete': False, 'score': {'success': True}},
        ]
        summary = summarize_results(results)
        self.assertEqual(1, summary['successCount'])
        self.assertEqual(2, summary['completedCount'])
        self.assertAlmostEqual(1 / 3, summary['successRate'])
        self.assertEqual(6, summary['meanEnvironmentSteps'])
        self.assertEqual(8, summary['usage']['input'])

    def test_deterministic_task_selection_is_stable(self):
        optimizer = Optimizer.__new__(Optimizer)
        optimizer.tasks = {'patch_development': [{'id': str(index)} for index in range(20)]}
        first = optimizer.deterministic_tasks('patch_development', 6, 'same-salt')
        second = optimizer.deterministic_tasks('patch_development', 6, 'same-salt')
        self.assertEqual(first, second)
        self.assertEqual(6, len(first))

    def test_generalized_candidate_patch_uses_requested_root_and_id(self):
        project_root = Path(__file__).resolve().parents[3]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = root / 'config.json'
            config = {
                'runId': 1,
                'outputRoot': str(root / 'output'),
                'models': {'modifier': {}},
                'teacherPolicy': {},
                'probePolicy': {},
            }
            write_json(config_path, config)
            pipeline = Pipeline(config_path)
            candidate_root = root / 'candidates'
            parent = candidate_root / 'pi-initial-v1'
            shutil.copytree(project_root / 'harness/candidates/pi-initial-v1', parent)
            task_root = root / 'proposal-cache'
            proposal = {
                'schemaVersion': 1,
                'parentHarnessId': 'pi-initial-v1',
                'decision': 'no_change',
                'targetComponent': 'P',
                'hypothesis': 'keep baseline',
                'evidenceTaskIds': [],
                'operations': [],
                'expectedRewardEffect': 'none',
                'preserve': [],
                'regressionRisks': [],
            }
            write_json(task_root / 'patches/P/parsed.json', proposal)
            child, returned = pipeline.patch_candidate(
                'pi',
                {'id': 'task/one', 'task_type': 'pick_and_place'},
                parent,
                'P',
                {'summary': 'test'},
                task_root,
                candidate_root=candidate_root,
                child_id='custom-child',
                status='training_candidate',
                notes='test candidate',
            )
            manifest = read_json(child / 'manifest.json')
            self.assertEqual(proposal, returned)
            self.assertEqual('custom-child', manifest['harnessId'])
            self.assertEqual('training_candidate', manifest['status'])
            self.assertEqual('pi-initial-v1', manifest['parentId'])


if __name__ == '__main__':
    unittest.main()
