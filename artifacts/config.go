package artifacts

import (
	"crypto/sha256"
	_ "embed"
	"fmt"
)

const (
	Directory = "./artifacts"
	Image     = "image_tower_int8.onnx"
	Text      = "text_tower_int8_mixed.onnx"
	Model     = "ViT-B-32/laion2b_s34b_b79k"
	Dimension = 512
	Element   = "int8"
)

//go:embed preprocess.json
var Preprocess string

func Hash() string { return fmt.Sprintf("%x", sha256.Sum256([]byte(Preprocess))) }
