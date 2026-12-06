uint index = thread_position_in_grid.x;
uint channel = index % CHANNELS;
uint head = channel / DK;
float parameter = float(alpha[index]) + float(dt_bias[channel]);
float softplus = max(parameter, 0.0f) + log(1.0f + exp(-abs(parameter)));
decay[index] = exp(-exp(float(a_log[head])) * softplus);
