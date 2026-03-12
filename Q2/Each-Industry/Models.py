import torch.nn as nn
import torch

class FeedforwardNN(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.network = nn.Sequential(
            # Layers decending 256->128->64->1
            nn.Linear(input_size, 256),
            nn.LayerNorm(256),  # LayerNorm for better stability
            nn.GELU(),  # GELU for better gradient flow
            nn.Dropout(0.3), # Preventing overfitting for large feature

            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.2), # duy tri su tong quat

            nn.Linear(64, 1)
        )

        # Initialize weights using Kaiming initialization
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='linear')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x):
        # Add gradient clipping in forward pass
        with torch.set_grad_enabled(True):
            output = self.network(x)
            if self.training:
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        return output

class RNN(nn.Module):
    def __init__(self, input_size, hidden_size=256, num_layers=3):
        super().__init__()
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )

        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=8,
            dropout=0.1
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),  # Changed dimension here
            nn.LayerNorm(hidden_size // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size // 2, 1)
        )

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        if self.training:
            def create_custom_forward(module):
                def custom_forward(*inputs):
                    return module(*inputs)
                return custom_forward

            rnn_out, _ = torch.utils.checkpoint.checkpoint(
                create_custom_forward(self.rnn),
                x
            )
        else:
            rnn_out, _ = self.rnn(x)

        # Apply attention
        attn_out, _ = self.attention(rnn_out.transpose(0, 1),
                                   rnn_out.transpose(0, 1),
                                   rnn_out.transpose(0, 1))
        attn_out = attn_out.transpose(0, 1)

        # Residual connection
        combined_output = rnn_out + attn_out

        # Use last hidden state
        last_hidden = combined_output[:, -1, :]

        return self.fc(last_hidden)

class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=4,
            dropout=dropout
        )

        self.layer_norm1 = nn.LayerNorm(hidden_size)
        self.layer_norm2 = nn.LayerNorm(hidden_size)

        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size)
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_input = lstm_out.permute(1, 0, 2)
        attn_output, _ = self.multihead_attn(attn_input, attn_input, attn_input)
        attn_output = attn_output.permute(1, 0, 2)
        attn_output = self.layer_norm1(lstm_out + attn_output)
        ff_output = self.feed_forward(attn_output)
        final_output = self.layer_norm2(attn_output + ff_output)
        last_output = final_output[:, -1, :]
        return self.fc(last_output)

class WaveNetBlock(nn.Module):
    def __init__(self, n_channels, n_layers, kernel_size=2, dilation_base=2):
        super().__init__()
        self.dilated_convs = nn.ModuleList([
            nn.Conv1d(n_channels, n_channels, kernel_size,
                      dilation=dilation_base ** i, padding='same')
            for i in range(n_layers)
        ])
        self.skip_connections = nn.ModuleList([
            nn.Conv1d(n_channels, n_channels, 1)
            for _ in range(n_layers)
        ])
        self.residual_connections = nn.ModuleList([
            nn.Conv1d(n_channels, n_channels, 1)
            for _ in range(n_layers)
        ])
        self.activation = nn.ReLU()

    def forward(self, x):
        original = x
        skip_connections = []

        for i, (conv, skip, res) in enumerate(zip(
                self.dilated_convs, self.skip_connections, self.residual_connections)):
            x_conv = conv(x)
            x_skip = skip(x_conv)
            x_res = res(x_conv)

            skip_connections.append(x_skip)
            x = self.activation(x_res + x)

        return x + original, sum(skip_connections)


class WaveNetModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, n_layers=3, kernel_size=2):
        super().__init__()

        self.input_projection = nn.Conv1d(input_size, hidden_size, 1)

        self.wavenet_blocks = nn.ModuleList([
            WaveNetBlock(hidden_size, n_layers, kernel_size)
            for _ in range(2)  # Stack of 2 WaveNet blocks
        ])

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size // 2, 1)
        )

    def forward(self, x):
        # Convert from [batch, seq_len, features] to [batch, features, seq_len]
        x = x.transpose(1, 2)
        x = self.input_projection(x)

        skip_connections = []
        for wavenet in self.wavenet_blocks:
            x, skip = wavenet(x)
            skip_connections.append(skip)

        x = sum(skip_connections)
        # Use the last time step features
        x = x[:, :, -1]
        return self.fc(x)


class ConvLSTMCell(nn.Module):
    def __init__(self, input_channels, hidden_channels, kernel_size):
        super().__init__()
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        padding = kernel_size // 2

        self.conv = nn.Conv2d(
            in_channels=input_channels + hidden_channels,
            out_channels=4 * hidden_channels,  # For input, forget, cell, output gates
            kernel_size=kernel_size,
            padding=padding
        )

    def forward(self, input_tensor, state):
        h_cur, c_cur = state
        combined = torch.cat([input_tensor, h_cur], dim=1)
        conv_output = self.conv(combined)

        # Split into gates
        cc_i, cc_f, cc_o, cc_g = torch.split(conv_output, self.hidden_channels, dim=1)

        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)

        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)

        return h_next, c_next


class HybridConvLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, kernel_size=3, num_layers=2):
        super().__init__()

        # Reshape input into 2D structure for ConvLSTM
        self.input_projection = nn.Linear(input_size, hidden_size * 2)
        self.hidden_size = hidden_size

        # ConvLSTM layers
        self.conv_lstm_cells = nn.ModuleList([
            ConvLSTMCell(
                input_channels=hidden_size * 2 if i == 0 else hidden_size,
                hidden_channels=hidden_size,
                kernel_size=kernel_size
            ) for i in range(num_layers)
        ])

        # 1D Convolution layers for temporal dependencies
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(hidden_size, hidden_size * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_size * 2),
            nn.ReLU(),
            nn.Conv1d(hidden_size * 2, hidden_size, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU()
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size // 2, 1)
        )

    def forward(self, x):
        batch_size, seq_len, _ = x.size()

        # Project and reshape input for ConvLSTM
        x = self.input_projection(x)
        x = x.view(batch_size, seq_len, self.hidden_size * 2, 1, 1)

        # Initialize states for all layers
        h = [torch.zeros(batch_size, self.hidden_size, 1, 1).to(x.device)
             for _ in self.conv_lstm_cells]
        c = [torch.zeros(batch_size, self.hidden_size, 1, 1).to(x.device)
             for _ in self.conv_lstm_cells]

        # Process sequence
        output_sequence = []
        for t in range(seq_len):
            input_t = x[:, t]

            for i, cell in enumerate(self.conv_lstm_cells):
                if i == 0:
                    h[i], c[i] = cell(input_t, (h[i], c[i]))
                else:
                    h[i], c[i] = cell(h[i - 1], (h[i], c[i]))

            output_sequence.append(h[-1])

        # Stack outputs and reshape
        output = torch.stack(output_sequence, dim=1)
        output = output.squeeze(-1).squeeze(-1)

        # Apply temporal convolutions
        output = self.temporal_conv(output.transpose(1, 2)).transpose(1, 2)

        # Use last output for prediction
        return self.fc(output[:, -1])
