#include <iostream>

int main() {
	int rows;
	int columns;
	

	std::cout<< "Specify rows" << '\n';
	std::cin>> rows;
	std::cout<< "Rows: " << rows << '\n';


	std::cout<< "Specify columns" << '\n';
	std::cin>> columns;
	std::cout<< "Columns: " << columns << '\n';
	
	int both = rows + columns;

	std::cout<< "Your matrix has " << both << " elements!\n";
	
	return 0;
}
