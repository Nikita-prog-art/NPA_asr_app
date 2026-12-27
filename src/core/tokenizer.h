// Detokenizer.  The vocabulary is embedded in the GGUF as an array of piece
// strings (tokenizer.ggml.tokens), so no tokenizer.model file is needed at
// runtime.  Two modes: SentencePiece pieces (e2e models) or plain characters
// concatenated as-is (GigaAM-v3 raw rnnt, 33 characters including space).
#pragma once

#include <string>
#include <vector>

namespace asr {

class Tokenizer {
public:
    Tokenizer() = default;
    explicit Tokenizer(std::vector<std::string> pieces, bool charwise = false)
        : pieces_(std::move(pieces)), charwise_(charwise) {}

    bool empty() const { return pieces_.empty(); }
    size_t size() const { return pieces_.size(); }
    bool charwise() const { return charwise_; }

    // SentencePiece mode: like SentencePieceProcessor::decode(), '▁' (U+2581)
    // becomes a space, <unk>/control pieces are dropped and leading/trailing
    // spaces are removed.  Char mode: pieces are concatenated verbatim.
    std::string decode(const std::vector<int> & tokens) const;

    // Single piece as stored (for debugging).
    const std::string & piece(int id) const;

private:
    std::vector<std::string> pieces_;
    bool charwise_ = false;
};

}  // namespace asr
