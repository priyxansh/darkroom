package store

import "context"

type Match struct {
	Rank     int     `json:"rank"`
	Distance float64 `json:"distance"`
	Path     string  `json:"path"`
}

func (s *Store) Search(ctx context.Context, v []int8, limit int) ([]Match, error) {
	data, err := vectorJSON(v)
	if err != nil {
		return nil, err
	}
	rows, err := s.db.QueryContext(ctx, `
  SELECT distance, files.path
  FROM vectors JOIN files ON files.id = vectors.rowid
  WHERE embedding MATCH vec_int8(?) AND k = ?
  ORDER BY distance`, data, limit)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	matches := []Match{}
	for rows.Next() {
		m := Match{Rank: len(matches) + 1}
		if err := rows.Scan(&m.Distance, &m.Path); err != nil {
			return nil, err
		}
		matches = append(matches, m)
	}
	return matches, rows.Err()
}

func (s *Store) VectorCount(ctx context.Context) (int64, error) {
	var count int64
	err := s.db.QueryRowContext(ctx, "SELECT count(*) FROM vectors").Scan(&count)
	return count, err
}
