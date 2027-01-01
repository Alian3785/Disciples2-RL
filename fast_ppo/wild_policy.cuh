// Ranked softmax with every legal action retained. Rows describe the game
// phase and menu, the proposed physical action and the legal action count.
constexpr int FAMILIES=52, STAGES=8, ROWS=FAMILIES*STAGES*9*9;
struct ActorRow {
    float cdf[9];
    int mode;
};
struct Token {int main,leaf;};
struct Estimate {float logits[9],value;};
