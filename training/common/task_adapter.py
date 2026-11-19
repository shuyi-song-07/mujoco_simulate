"""Task-dependent model availability; never modifies frozen resume configuration."""
def validate_model(algorithm, supported):
    if algorithm not in supported:
        raise ValueError(f'This task supports {supported}; {algorithm} has not been adapted')


def configure_defaults(config, task, algorithm, supported):
    validate_model(algorithm, supported)
    # Only observation/action projections depend on the robot. Frozen resumes
    # never call this new-run default resolver.
    from tasks.data_schema import schema_for
    schema = schema_for(task.manifest)
    config['model'].update(state_dim=schema.state_dim, action_dim=schema.action_dim)
    if task.manifest.get('evaluation_config'):
        from rollout.common.evaluation_settings import task_evaluation
        from training.protocol import rollout_defaults
        evaluation = task_evaluation(task, algorithm)
        schedule = {'execution': evaluation['execution'], 'execute_steps': evaluation['n_action_steps'],
                    'temporal_ensemble_coeff': evaluation['temporal_ensemble_coeff']
                    if evaluation['execution'] == 'temporal_ensemble' else None}
        if schedule != rollout_defaults(config):
            config['rollout_defaults'] = schedule
    return config
