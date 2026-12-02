//
// Created by lfc on 2021/3/1.
//

#ifndef SRC_GAZEBO_CSV_READER_HPP
#define SRC_GAZEBO_CSV_READER_HPP

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

class CsvReader {
 public:
    static bool ReadCsvFile(std::string file_name, std::vector<std::vector<double>>& datas) {
        std::fstream file_stream;
        file_stream.open(file_name, std::ios::in);
        if (file_stream.is_open()) {
            std::string first_line;
            if (std::getline(file_stream, first_line, '\n')) {
                std::stringstream first_stream(first_line);
                std::vector<double> first_data;
                bool first_ok = true;
                try {
                    while (!first_stream.eof()) {
                        std::string value;
                        std::getline(first_stream, value, ',');
                        if (!value.empty()) {
                            first_data.push_back(std::stod(value));
                        }
                    }
                } catch (...) {
                    first_ok = false;
                }
                if (first_ok && first_data.size() == 3) {
                    datas.push_back(first_data);
                }
            }
            while (!file_stream.eof()) {
                std::string line_str;
                std::getline(file_stream, line_str, '\n');
                std::stringstream line_stream;
                line_stream << line_str;
                std::vector<double> data;
                try {
                    while (!line_stream.eof()) {
                        std::string value;
                        std::getline(line_stream, value, ',');
                        data.push_back(std::stod(value));
                    }
                } catch (...) {
                    std::cerr << "cannot convert str:" << line_str << "\n";
                    continue;
                }
                datas.push_back(data);
            }
            std::cerr << "data size:" << datas.size() << "\n";
            return true;
        } else {
            std::cerr << "cannot read csv file!" << file_name << "\n";
        }
        return false;
    }
};

#endif  // SRC_GAZEBO_CSV_READER_HPP
