# Development Notes

## Progress Log

### November 2025

- Initial data exploration completed
- Database setup with SQLite
- RFM analysis implemented
- Customer segmentation working well with 4 clusters

## TODO

- [ ] Add more visualization options
- [ ] Try DBSCAN clustering as alternative
- [ ] Implement time-series forecasting
- [ ] Build simple dashboard

## Ideas

- Could add recommendation system based on purchase patterns
- Market basket analysis might reveal interesting product combinations
- Interactive Plotly charts would be nice

## Issues/Notes

- SQLAlchemy was overkill, switched to sqlite3
- Some age values in data look suspicious (should validate)
- Consider adding data validation step before analysis
